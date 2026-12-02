#!/usr/bin/env python3
"""
Phase 3: Generate training JSONL for FantasyID CoT fine-tuning.

Builds dialogue pairs (human prompt + GPT response) for each training image,
following the domain-specific prompt format from Vidit et al. Figure 3.

Output: data/sft/fantasyid-train-cot.jsonl (absolute image paths)

Runs on CPU. No GPU needed.

Usage:
  python generate_fantasyid_cot_jsonl.py
"""

import json
import os
import sys


def build_human_prompt(ev: dict, ocr_text: str) -> str:
    """Build the domain-specific human prompt with forensic evidence."""

    # OCR text
    if ocr_text:
        ocr_line = ocr_text[:500]
    else:
        ocr_line = "(not available)"

    # Per-region measurement lines
    region_lines = []
    for idx, r in enumerate(ev["regions"], 1):
        bbox = r["bbox"]
        region_lines.append(
            f"  Region {idx} [{r['field_name']}, {bbox[0]},{bbox[1]},{bbox[2]},{bbox[3]}]: "
            f"ELA={r['ela_energy']:.4f}, SRM={r['srm_energy']:.4f}"
        )
    region_str = "\n".join(region_lines) if region_lines else "  (no annotated regions)"

    prompt = f"""<image>
You are analyzing a recaptured photograph of a printed synthetic ID card, generated for research purposes. This card was first digitally generated, then physically printed on a PVC card and finally recaptured via a camera or scanner.

Important Context: The ID is entirely artificial. Rendering flaws from synthetic generation, printing, and recapture are natural and should be ignored. Focus only on post-recapture digital tampering.

OCR Extracted: {ocr_line}

Forensic evidence from automated analysis:
- {ev['n_regions']} regions detected
- Image ELA: mean={ev['image_ela_mean']:.4f}, std={ev['image_ela_std']:.4f}
- Per-region measurements:
{region_str}

Examine text consistency, edge artifacts, and compression patterns. Provide a step-by-step forensic analysis, then classify as TAMPERED or BONAFIDE."""

    return prompt


def main():
    import argparse
    ap = argparse.ArgumentParser()
    data = os.environ.get("TAMPERLENS_DATA", "data")
    ap.add_argument("--fantasyid-dir", default=os.path.join(data, "FantasyID"))
    ap.add_argument("--output",
                    default=os.path.join(data, "sft", "fantasyid-train-cot.jsonl"))
    args = ap.parse_args()
    fantasyid_root = args.fantasyid_dir

    evidence_path = os.path.join(fantasyid_root, "evidence_cache.json")
    cot_path = os.path.join(fantasyid_root, "cot_annotations.json")
    ocr_path = os.path.join(fantasyid_root, "ocr_cache.json")

    output_path = args.output

    # Validate inputs exist
    for p, name in [(evidence_path, "evidence_cache.json"),
                    (cot_path, "cot_annotations.json")]:
        if not os.path.isfile(p):
            print(f"ERROR: {p} not found. Run previous phases first.")
            sys.exit(1)

    # Load all data
    with open(evidence_path, "r") as f:
        evidence_cache = json.load(f)
    print(f"Loaded evidence_cache.json: {len(evidence_cache)} entries")

    with open(cot_path, "r") as f:
        cot_annotations = json.load(f)
    print(f"Loaded cot_annotations.json: {len(cot_annotations)} entries")

    ocr_cache = {}
    if os.path.isfile(ocr_path):
        with open(ocr_path, "r") as f:
            ocr_cache = json.load(f)
        print(f"Loaded ocr_cache.json: {len(ocr_cache)} entries")
    else:
        print("WARNING: ocr_cache.json not found, OCR text will be empty")

    # Ensure output directory exists
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    # Build JSONL entries for training images
    entries = []
    skipped = 0

    for img_path in sorted(cot_annotations.keys()):
        # Only training images (should already be filtered, but double-check)
        if not img_path.startswith("train/"):
            continue

        if img_path not in evidence_cache:
            skipped += 1
            continue

        ev = evidence_cache[img_path]
        cot_text = cot_annotations[img_path]

        # Get OCR text
        ocr_text = ""
        if img_path in ocr_cache:
            ocr_entry = ocr_cache[img_path]
            if isinstance(ocr_entry, dict):
                ocr_text = ocr_entry.get("text", "")
            elif isinstance(ocr_entry, str):
                ocr_text = ocr_entry

        # Build absolute image path
        abs_image_path = os.path.abspath(os.path.join(fantasyid_root, img_path))

        # Build human prompt
        human_prompt = build_human_prompt(ev, ocr_text)

        # Build the dialogue entry
        entry = {
            "id": img_path,
            "image": abs_image_path,
            "conversations": [
                {
                    "from": "human",
                    "value": human_prompt,
                },
                {
                    "from": "gpt",
                    "value": cot_text,
                },
            ],
        }
        entries.append(entry)

    print(f"\nBuilt {len(entries)} JSONL entries (skipped {skipped})")

    # Count tampered vs bonafide
    tampered = sum(1 for e in entries
                   if "VERDICT: TAMPERED" in e["conversations"][1]["value"])
    bonafide = sum(1 for e in entries
                   if "VERDICT: BONAFIDE" in e["conversations"][1]["value"])
    print(f"  Tampered: {tampered}")
    print(f"  Bonafide: {bonafide}")

    # Write JSONL
    with open(output_path, "w") as f:
        for entry in entries:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    file_size = os.path.getsize(output_path)
    print(f"\nSaved to {output_path}")
    print(f"  File size: {file_size / 1024:.0f} KB")
    print(f"  Line count: {len(entries)}")

    # Print a sample entry
    if entries:
        sample = entries[0]
        print(f"\n--- Sample Entry (id={sample['id']}) ---")
        print(f"Image: {sample['image']}")
        print(f"Human prompt (first 300 chars):")
        print(sample["conversations"][0]["value"][:300])
        print("...")
        print(f"GPT response (first 300 chars):")
        print(sample["conversations"][1]["value"][:300])
        print("...")


if __name__ == "__main__":
    main()
