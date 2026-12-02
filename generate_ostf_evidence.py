#!/usr/bin/env python3
"""
Phase 1: Generate forensic evidence (ELA + SRM + contrast, plus noise /
frequency / colour features) for OSTF images.

For each image, computes per-region and image-level forensic features.
Region source:
  --region-source annotation  regions are the OSTF text boxes from the .pk
                              split files (the recipe used for the training
                              JSONLs; labels come from the annotation)
  --region-source detected    regions come from the text-line proposer in
                              FantasyID/localization/m1_proposer.py (the one
                              eval_joint_cot.py uses); a detected region is
                              labelled tampered when it overlaps an
                              annotated tampered box

Output: <ostf-dir>/evidence_cache.json
Runs on CPU. No GPU needed.

Usage:
  python generate_ostf_evidence.py --ostf-dir data/OSTF --split train
  python generate_ostf_evidence.py --ostf-dir data/OSTF --split both \
      --region-source detected
"""
import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2
import numpy as np

from bmvc_v4.tamperlens.region_features import ImageMaps

# ============================================================================
#  OSTF annotation loading
# ============================================================================

ALL_METHODS = [
    "anytext", "derend", "diffste", "mostel", "srnet",
    "stefann", "textdiff", "textocr", "udifftext",
]


def load_ostf_records(ostf_root: str, split: str):
    """Load OSTF records from pickle files."""
    records = []
    pks_dir = os.path.join(ostf_root, "pks")
    for method in ALL_METHODS:
        pk_path = os.path.join(pks_dir, f"{method}_{split}.pk")
        if not os.path.isfile(pk_path):
            continue
        with open(pk_path, "rb") as f:
            data = pickle.load(f)
        for img_key, ann in data.items():
            bboxes = ann["b"]
            is_tampered = bool(np.any(bboxes[:, 4] == 1))
            records.append({
                "image_path": img_key,
                "h": ann["h"],
                "w": ann["w"],
                "bboxes": bboxes,
                "method": method,
                "is_tampered": is_tampered,
            })
    return records


# ============================================================================
#  Main
# ============================================================================

def _overlap_label(box, gt_boxes) -> int:
    """1 if `box` overlaps an annotated tampered box (IoU >= 0.3 or >= 50%
    of the detected box inside it)."""
    x0, y0, x1, y1 = box
    area = max(1e-6, (x1 - x0) * (y1 - y0))
    for g in gt_boxes:
        if int(g[4]) != 1:
            continue
        ix = max(0.0, min(x1, g[2]) - max(x0, g[0]))
        iy = max(0.0, min(y1, g[3]) - max(y0, g[1]))
        inter = ix * iy
        garea = max(1e-6, (g[2] - g[0]) * (g[3] - g[1]))
        if inter / (area + garea - inter) >= 0.3 or inter / area >= 0.5:
            return 1
    return 0


def process_image(ostf_root: str, rec: dict,
                  region_source: str = "annotation") -> dict:
    """Compute forensic evidence for a single image."""
    img_path = os.path.join(ostf_root, rec["image_path"])
    bboxes = rec["bboxes"]  # (N, 5): x1, y1, x2, y2, label

    image = cv2.imread(img_path)
    if image is None:
        return None

    maps = ImageMaps(image)
    image_ela_mean = float(np.mean(maps.ela))
    image_ela_std = float(np.std(maps.ela))
    image_srm_mean = float(np.mean(np.abs(maps.srm)))

    if region_source == "detected":
        from FantasyID.localization import m1_proposer
        prop = m1_proposer.propose_from_array(image)
        boxes = []
        for line in prop["text_lines"]:
            x, y, w, h = line["bbox"]
            box = [x, y, x + w, y + h]
            boxes.append((box, _overlap_label(box, bboxes.tolist())))
    else:
        boxes = [(bboxes[i, :4].tolist(), int(bboxes[i, 4]))
                 for i in range(bboxes.shape[0])]

    # Compute per-region features
    regions = []
    for bbox, label in boxes:
        f = maps.region_features(bbox)
        regions.append({
            "bbox": [round(float(b), 1) for b in bbox],
            "label": label,
            "ela_energy": round(f["ELA"], 4),
            "srm_energy": round(f["SRM"], 4),
            "contrast": round(f["Contrast"], 4),
            "noise_level": round(f["Noise"], 4),
            "freq_ratio": round(f["Freq"], 4),
            "color_div": round(f["Colour"], 4),
        })

    n_tampered = sum(1 for r in regions if r["label"] == 1)

    return {
        "regions": regions,
        "image_ela_mean": round(image_ela_mean, 4),
        "image_ela_std": round(image_ela_std, 4),
        "image_srm_mean": round(image_srm_mean, 4),
        "n_regions": len(regions),
        "n_tampered": n_tampered,
        "is_tampered": rec["is_tampered"],
        "method": rec["method"],
        "h": rec["h"],
        "w": rec["w"],
        "region_source": region_source,
    }


def main():
    parser = argparse.ArgumentParser()
    data = os.environ.get("TAMPERLENS_DATA", "data")
    parser.add_argument("--ostf-dir", default=os.path.join(data, "OSTF"),
                        help="OSTF root directory (contains pks/)")
    parser.add_argument("--output", default=None,
                        help="default: <ostf-dir>/evidence_cache.json")
    parser.add_argument("--split", default="train", choices=["train", "test", "both"])
    parser.add_argument("--region-source", default="annotation",
                        choices=["annotation", "detected"])
    args = parser.parse_args()

    ostf_root = args.ostf_dir
    output_path = args.output or os.path.join(ostf_root, "evidence_cache.json")

    # Load records
    records = []
    if args.split in ("train", "both"):
        train_recs = load_ostf_records(ostf_root, "train")
        print(f"Train records: {len(train_recs)}")
        records.extend(train_recs)
    if args.split in ("test", "both"):
        test_recs = load_ostf_records(ostf_root, "test")
        print(f"Test records: {len(test_recs)}")
        records.extend(test_recs)

    print(f"Total images to process: {len(records)}")

    # Process all images
    evidence_cache = {}
    t0 = time.time()
    failed = 0

    for i, rec in enumerate(records):
        result = process_image(ostf_root, rec, args.region_source)
        if result is None:
            failed += 1
            continue
        evidence_cache[rec["image_path"]] = result

        if (i + 1) % 200 == 0:
            elapsed = time.time() - t0
            rate = (i + 1) / elapsed
            remaining = (len(records) - i - 1) / rate
            print(f"  [{i + 1}/{len(records)}] {rate:.1f} img/s, "
                  f"~{remaining:.0f}s remaining, {failed} failed")

    elapsed = time.time() - t0
    print(f"\nDone: {len(evidence_cache)} images in {elapsed:.1f}s "
          f"({len(evidence_cache) / elapsed:.1f} img/s), {failed} failed")

    # Save
    with open(output_path, "w") as f:
        json.dump(evidence_cache, f, indent=1)
    print(f"Saved to {output_path} ({os.path.getsize(output_path) / 1024:.0f} KB)")

    # Summary stats
    tampered_elas = []
    real_elas = []
    for entry in evidence_cache.values():
        for r in entry["regions"]:
            if r["label"] == 1:
                tampered_elas.append(r["ela_energy"])
            else:
                real_elas.append(r["ela_energy"])

    if tampered_elas and real_elas:
        print(f"\nELA energy summary:")
        print(f"  Tampered regions: mean={np.mean(tampered_elas):.4f}, "
              f"std={np.std(tampered_elas):.4f} (n={len(tampered_elas)})")
        print(f"  Authentic regions: mean={np.mean(real_elas):.4f}, "
              f"std={np.std(real_elas):.4f} (n={len(real_elas)})")


if __name__ == "__main__":
    main()
