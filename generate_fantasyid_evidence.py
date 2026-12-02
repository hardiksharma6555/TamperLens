#!/usr/bin/env python3
"""
Phase 1: Generate forensic evidence (ELA + SRM + contrast, plus noise /
frequency / colour features) for FantasyID images.

Region source:
  --region-source annotation  regions are the rectangles in the per-image
                              FantasyID JSON annotations (the recipe used for
                              the training JSONLs)
  --region-source detected    regions come from the text-line proposer in
                              FantasyID/localization/m1_proposer.py (the one
                              eval_joint_cot.py uses); a detected region gets
                              provenance "altered" when it overlaps an
                              annotated altered rectangle

OCR text is taken from <fantasyid-dir>/ocr_cache.json when present
(see extract_ocr_cache.py).

Output: <fantasyid-dir>/evidence_cache.json
Runs on CPU. No GPU needed.

Usage:
  python generate_fantasyid_evidence.py --fantasyid-dir data/FantasyID
"""

import csv
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bmvc_v4.tamperlens.region_features import ImageMaps

# ============================================================================
#  FantasyID data loading
# ============================================================================

def load_csv_records(csv_path: str) -> list:
    """Load records from a FantasyID CSV file.
    CSV format: path,is_attack,attack_type (header on first line)
    """
    records = []
    with open(csv_path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            records.append({
                "path": row["path"],
                "is_attack": row["is_attack"].strip() == "True",
                "attack_type": row["attack_type"].strip(),
            })
    return records


def load_json_annotation(fantasyid_root: str, image_rel_path: str) -> list:
    """Load region annotations from the per-image JSON file.
    Returns list of dicts with bbox (x1,y1,x2,y2), field_name, provenance.
    """
    # Replace image extension with .json
    json_rel = os.path.splitext(image_rel_path)[0] + ".json"
    json_path = os.path.join(fantasyid_root, json_rel)

    if not os.path.isfile(json_path):
        return []

    with open(json_path, "r") as f:
        data = json.load(f)

    regions = []
    for r in data.get("regions", []):
        sa = r.get("shape_attributes", {})
        ra = r.get("region_attributes", {})

        if sa.get("name") != "rect":
            continue

        x = sa.get("x", 0)
        y = sa.get("y", 0)
        w = sa.get("width", 0)
        h = sa.get("height", 0)

        # Convert (x, y, width, height) to (x1, y1, x2, y2)
        x1, y1, x2, y2 = x, y, x + w, y + h

        field_name = ra.get("field_name", "unknown")
        provenance = ra.get("region_provenance", "original")

        regions.append({
            "bbox": [x1, y1, x2, y2],
            "field_name": field_name,
            "provenance": provenance,
        })

    return regions


# ============================================================================
#  Main processing
# ============================================================================

def _overlap(box, ref) -> bool:
    ix = max(0.0, min(box[2], ref[2]) - max(box[0], ref[0]))
    iy = max(0.0, min(box[3], ref[3]) - max(box[1], ref[1]))
    inter = ix * iy
    a = max(1e-6, (box[2] - box[0]) * (box[3] - box[1]))
    b = max(1e-6, (ref[2] - ref[0]) * (ref[3] - ref[1]))
    return inter / (a + b - inter) >= 0.3 or inter / a >= 0.5


def process_image(fantasyid_root: str, rel_path: str, is_attack: bool,
                  attack_type: str, ocr_cache: dict,
                  region_source: str = "annotation") -> dict:
    """Compute forensic evidence for a single FantasyID image."""
    img_path = os.path.join(fantasyid_root, rel_path)

    image = cv2.imread(img_path)
    if image is None:
        return None

    # Compute image-level features
    maps = ImageMaps(image)
    image_ela_mean = float(np.mean(maps.ela))
    image_ela_std = float(np.std(maps.ela))
    image_srm_mean = float(np.mean(np.abs(maps.srm)))

    # Load region annotations from JSON
    json_regions = load_json_annotation(fantasyid_root, rel_path)
    if region_source == "detected":
        from FantasyID.localization import m1_proposer
        prop = m1_proposer.propose_from_array(image)
        altered = [jr["bbox"] for jr in json_regions
                   if jr["provenance"] == "altered"]
        detected = []
        for line in prop["text_lines"]:
            x, y, w, h = line["bbox"]
            box = [x, y, x + w, y + h]
            detected.append({
                "bbox": box,
                "field_name": line.get("slot_type", "text_value"),
                "provenance": ("altered" if any(
                    _overlap(box, a) for a in altered) else "original"),
            })
        json_regions = detected

    # Compute per-region forensic features
    regions = []
    n_altered = 0
    for jr in json_regions:
        bbox = jr["bbox"]
        f = maps.region_features(bbox)

        provenance = jr["provenance"]
        if provenance == "altered":
            n_altered += 1

        regions.append({
            "bbox": [round(float(b), 1) for b in bbox],
            "field_name": jr["field_name"],
            "provenance": provenance,
            "ela_energy": round(f["ELA"], 4),
            "srm_energy": round(f["SRM"], 4),
            "contrast": round(f["Contrast"], 4),
            "noise_level": round(f["Noise"], 4),
            "freq_ratio": round(f["Freq"], 4),
            "color_div": round(f["Colour"], 4),
        })

    # OCR text
    ocr_text = ""
    if rel_path in ocr_cache:
        ocr_entry = ocr_cache[rel_path]
        if isinstance(ocr_entry, dict):
            ocr_text = ocr_entry.get("text", "")
        elif isinstance(ocr_entry, str):
            ocr_text = ocr_entry

    return {
        "regions": regions,
        "image_ela_mean": round(image_ela_mean, 4),
        "image_ela_std": round(image_ela_std, 4),
        "image_srm_mean": round(image_srm_mean, 4),
        "n_regions": len(regions),
        "n_altered": n_altered,
        "is_attack": is_attack,
        "attack_type": attack_type,
        "ocr_text": ocr_text,
    }


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--fantasyid-dir",
                    default=os.path.join(os.environ.get("TAMPERLENS_DATA", "data"),
                                         "FantasyID"),
                    help="FantasyID root (contains train.csv, test.csv)")
    ap.add_argument("--output", default=None,
                    help="default: <fantasyid-dir>/evidence_cache.json")
    ap.add_argument("--splits", default="train", choices=["train", "test", "both"])
    ap.add_argument("--region-source", default="annotation",
                    choices=["annotation", "detected"])
    args = ap.parse_args()
    fantasyid_root = args.fantasyid_dir
    output_path = args.output or os.path.join(fantasyid_root, "evidence_cache.json")

    # Load both train.csv and test.csv
    train_csv = os.path.join(fantasyid_root, "train.csv")
    test_csv = os.path.join(fantasyid_root, "test.csv")

    records = []
    if args.splits in ("train", "both") and os.path.isfile(train_csv):
        train_recs = load_csv_records(train_csv)
        print(f"Train records: {len(train_recs)}")
        records.extend(train_recs)
    else:
        print(f"WARNING: {train_csv} not found")

    if args.splits in ("test", "both") and os.path.isfile(test_csv):
        test_recs = load_csv_records(test_csv)
        print(f"Test records: {len(test_recs)}")
        records.extend(test_recs)
    else:
        print(f"WARNING: {test_csv} not found")

    print(f"Total images to process: {len(records)}")

    # Load OCR cache
    ocr_cache_path = os.path.join(fantasyid_root, "ocr_cache.json")
    ocr_cache = {}
    if os.path.isfile(ocr_cache_path):
        with open(ocr_cache_path, "r") as f:
            ocr_cache = json.load(f)
        print(f"OCR cache loaded: {len(ocr_cache)} entries")
    else:
        print("WARNING: ocr_cache.json not found, OCR text will be empty")

    # Process all images
    evidence_cache = {}
    t0 = time.time()
    failed = 0
    no_json = 0

    for i, rec in enumerate(records):
        rel_path = rec["path"]
        result = process_image(
            fantasyid_root, rel_path,
            rec["is_attack"], rec["attack_type"], ocr_cache,
            args.region_source,
        )
        if result is None:
            failed += 1
            if (failed <= 5):
                print(f"  FAILED to load: {rel_path}")
            continue

        if result["n_regions"] == 0:
            no_json += 1

        evidence_cache[rel_path] = result

        if (i + 1) % 200 == 0:
            elapsed = time.time() - t0
            rate = (i + 1) / elapsed
            remaining = (len(records) - i - 1) / rate
            print(f"  [{i + 1}/{len(records)}] {rate:.1f} img/s, "
                  f"~{remaining:.0f}s remaining, {failed} failed")

    elapsed = time.time() - t0
    print(f"\nDone: {len(evidence_cache)} images in {elapsed:.1f}s "
          f"({len(evidence_cache) / max(elapsed, 0.001):.1f} img/s)")
    print(f"  Failed to load: {failed}")
    print(f"  No JSON annotations: {no_json}")

    # Save
    with open(output_path, "w") as f:
        json.dump(evidence_cache, f, indent=1)
    print(f"Saved to {output_path} ({os.path.getsize(output_path) / 1024:.0f} KB)")

    # Summary stats
    attack_count = sum(1 for e in evidence_cache.values() if e["is_attack"])
    bonafide_count = sum(1 for e in evidence_cache.values() if not e["is_attack"])
    print(f"\nBreakdown: {attack_count} attack, {bonafide_count} bonafide")

    altered_elas = []
    original_elas = []
    for entry in evidence_cache.values():
        for r in entry["regions"]:
            if r["provenance"] == "altered":
                altered_elas.append(r["ela_energy"])
            else:
                original_elas.append(r["ela_energy"])

    if altered_elas and original_elas:
        print(f"\nELA energy summary:")
        print(f"  Altered regions:  mean={np.mean(altered_elas):.4f}, "
              f"std={np.std(altered_elas):.4f} (n={len(altered_elas)})")
        print(f"  Original regions: mean={np.mean(original_elas):.4f}, "
              f"std={np.std(original_elas):.4f} (n={len(original_elas)})")


if __name__ == "__main__":
    main()
