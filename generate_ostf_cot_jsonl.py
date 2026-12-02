#!/usr/bin/env python3
"""
Phase 3: Convert CoT annotations + evidence to Qwen SFT JSONL format.

Produces training data in the qwen-vl-finetune JSONL format (one image
path plus a human/gpt message pair per line).

Requires:
  - <ostf-dir>/evidence_cache.json (from generate_ostf_evidence.py, Phase 1)
  - <ostf-dir>/cot_annotations.json (from generate_ostf_cot_templates.py, Phase 2)

Output: data/sft/ostf-train-cot.jsonl (image paths are absolute, so the
dataset entry in qwen-vl-finetune uses data_path="")

Usage:
  python generate_ostf_cot_jsonl.py --ostf-dir data/OSTF
  python generate_ostf_cot_jsonl.py --oversample 2  # 2x oversample tampered images
"""

import argparse
import json
import os
import random
import sys
from pathlib import Path


def build_prompt(evidence: dict) -> str:
    """Build the human prompt with forensic evidence for an OSTF image."""
    regions = evidence["regions"]
    n_regions = evidence["n_regions"]

    # Build region evidence lines
    region_lines = []
    for i, r in enumerate(regions[:15]):  # limit to 15 regions for prompt length
        bbox = r["bbox"]
        region_lines.append(
            f"  Region {i + 1} [{bbox[0]:.0f},{bbox[1]:.0f},{bbox[2]:.0f},{bbox[3]:.0f}]: "
            f"ELA={r['ela_energy']:.3f}, SRM={r['srm_energy']:.3f}"
        )
    if len(regions) > 15:
        region_lines.append(f"  ... and {len(regions) - 15} more regions")

    region_text = "\n".join(region_lines)

    prompt = (
        f"<image>\n"
        f"Analyze this scene text image for signs of text manipulation.\n"
        f"\n"
        f"Forensic evidence from automated analysis:\n"
        f"- {n_regions} text regions detected\n"
        f"- Image ELA: mean={evidence['image_ela_mean']:.3f}, "
        f"std={evidence['image_ela_std']:.3f}\n"
        f"- Per-region measurements:\n"
        f"{region_text}\n"
        f"\n"
        f"Examine font consistency, color matching, edge artifacts, and "
        f"compression patterns across all text regions. Provide a step-by-step "
        f"forensic analysis, then classify the image as MANIPULATED or PRISTINE."
    )
    return prompt


def main():
    parser = argparse.ArgumentParser()
    data = os.environ.get("TAMPERLENS_DATA", "data")
    parser.add_argument("--ostf-dir", default=os.path.join(data, "OSTF"))
    parser.add_argument("--evidence", default=None,
                        help="default: <ostf-dir>/evidence_cache.json")
    parser.add_argument("--cot", default=None,
                        help="default: <ostf-dir>/cot_annotations.json")
    parser.add_argument(
        "--output",
        default=os.path.join(data, "sft", "ostf-train-cot.jsonl"),
    )
    parser.add_argument("--oversample", type=int, default=2,
                        help="Oversample tampered images by this factor")
    parser.add_argument("--split", default="train",
                        help="Only include images from this split")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    ostf_root = args.ostf_dir
    evidence_path = args.evidence or os.path.join(ostf_root, "evidence_cache.json")
    cot_path = args.cot or os.path.join(ostf_root, "cot_annotations.json")
    output_path = args.output

    # Load data
    print(f"Loading evidence from {evidence_path}...")
    with open(evidence_path) as f:
        evidence_cache = json.load(f)

    print(f"Loading CoT annotations from {cot_path}...")
    with open(cot_path) as f:
        cot_annotations = json.load(f)

    print(f"  Evidence entries: {len(evidence_cache)}")
    print(f"  CoT entries: {len(cot_annotations)}")

    # Filter to training split only
    # Training images are those loaded from *_train.pk files
    # We need to reload train records to know which images are in the train split
    import pickle
    import numpy as np

    all_methods = [
        "anytext", "derend", "diffste", "mostel", "srnet",
        "stefann", "textdiff", "textocr", "udifftext",
    ]
    train_images = set()
    pks_dir = os.path.join(ostf_root, "pks")
    for method in all_methods:
        pk_path = os.path.join(pks_dir, f"{method}_train.pk")
        if not os.path.isfile(pk_path):
            continue
        with open(pk_path, "rb") as f:
            data = pickle.load(f)
        for img_key in data.keys():
            train_images.add(img_key)

    print(f"  Train images: {len(train_images)}")

    # Build JSONL entries
    entries = []
    n_manipulated = 0
    n_pristine = 0
    n_skipped = 0

    for img_path in sorted(train_images):
        if img_path not in evidence_cache or img_path not in cot_annotations:
            n_skipped += 1
            continue

        evidence = evidence_cache[img_path]
        cot_text = cot_annotations[img_path]

        prompt = build_prompt(evidence)
        is_tampered = evidence["is_tampered"]

        entry = {
            "image": os.path.abspath(os.path.join(ostf_root, img_path)),
            "conversations": [
                {"from": "human", "value": prompt},
                {"from": "gpt", "value": cot_text},
            ],
        }

        entries.append(entry)

        if is_tampered:
            n_manipulated += 1
            # Oversample tampered images
            for _ in range(args.oversample - 1):
                entries.append(entry)
        else:
            n_pristine += 1

    # Shuffle
    random.shuffle(entries)

    print(f"\nJSONL entries:")
    print(f"  Manipulated (before oversample): {n_manipulated}")
    print(f"  Pristine: {n_pristine}")
    print(f"  Total after {args.oversample}x oversample: {len(entries)}")
    print(f"  Skipped (no evidence/cot): {n_skipped}")

    # Write JSONL
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, "w") as f:
        for entry in entries:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    print(f"\nSaved to {output_path}")
    print(f"  File size: {os.path.getsize(output_path) / 1024:.0f} KB")
    print(f"  Lines: {len(entries)}")

    # Print a sample entry
    if entries:
        print(f"\n--- Sample JSONL entry ---")
        sample = entries[0]
        print(f"Image: {sample['image']}")
        print(f"Prompt (first 200 chars): {sample['conversations'][0]['value'][:200]}...")
        print(f"Response (first 200 chars): {sample['conversations'][1]['value'][:200]}...")


if __name__ == "__main__":
    main()
