#!/usr/bin/env python3
"""Build canonical OSTF + FID splits for the fair-comparison benchmark.

Two input modes:

  --source datasets (default)
      Reads the raw datasets directly:
        <data>/OSTF/pks/<method>_{train,test}.pk   (OSTF text boxes + labels)
        <data>/FantasyID/{train,test}.csv           (path,is_attack,attack_type)
        <data>/FantasyID/<image>.json               (per-image region annotation)
  --source sft_jsonl
      Reads stage-1 SFT JSONLs (--train_in / --test_in) whose rows carry
      "image", "image_hw", "domain", "method" and "gt_boxes".

Writes (default):
  - data/splits/canonical_train.jsonl
  - data/splits/canonical_val.jsonl   (10% holdout from train, seeded)
  - data/splits/canonical_test.jsonl

Each row has a minimal, normalised schema that every baseline trainer can
consume, regardless of paradigm (pixel-segmentation, VLM, agent):

{
  "image_id": "fid/test/attack/digital_3/iphone15pro/usa-0001_03",
  "image_path": "FantasyID/test/attack/...jpg",  # relative to the data root
  "image_hw": [H, W],                      # native dimensions
  "domain": "fid" | "ostf",
  "method": "digital_3" | "stefann" | ... ,
  "label": "manipulated" | "pristine",
  "gt_boxes_norm": [[x0,y0,x1,y1], ...],   # normalised [0,1] xyxy, relative to native HW
  "gt_field_names": ["dob","name","face",...]  # FID only; OSTF leaves []
}
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

DATA_ROOT = os.environ.get("TAMPERLENS_DATA", "data")
OSTF_METHODS = [
    "anytext", "derend", "diffste", "mostel", "srnet", "stefann", "textdiff",
    "textocr", "udifftext"
]


def _clip_norm(x0, y0, x1, y1, W, H):
    x0, x1 = max(0.0, x0 / W), min(1.0, x1 / W)
    y0, y1 = max(0.0, y0 / H), min(1.0, y1 / H)
    return [x0, y0, x1, y1] if (x1 > x0 and y1 > y0) else None


def rows_from_ostf(ostf_root: str, split: str, data_root: str) -> list[dict]:
    import pickle
    rows = []
    for method in OSTF_METHODS:
        pk = os.path.join(ostf_root, "pks", f"{method}_{split}.pk")
        if not os.path.isfile(pk):
            continue
        with open(pk, "rb") as f:
            data = pickle.load(f)
        for key, ann in data.items():
            b = np.asarray(ann["b"])
            H, W = int(ann["h"]), int(ann["w"])
            boxes = []
            for r in b:
                if int(r[4]) == 1:
                    nb = _clip_norm(float(r[0]), float(r[1]), float(r[2]),
                                    float(r[3]), W, H)
                    if nb:
                        boxes.append(nb)
            full = os.path.join(ostf_root, key)
            rows.append({
                "image_id": f"ostf/{method}/{os.path.splitext(key)[0]}",
                "image_path": os.path.relpath(full, data_root),
                "image_hw": [H, W],
                "domain": "ostf",
                "method": method,
                "label": "manipulated" if boxes else "pristine",
                "gt_boxes_norm": boxes,
                "gt_field_names": [],
            })
    return rows


def rows_from_fid(fid_root: str, split: str, data_root: str) -> list[dict]:
    import csv
    from PIL import Image
    rows = []
    csv_path = os.path.join(fid_root, f"{split}.csv")
    if not os.path.isfile(csv_path):
        return rows
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            rel = row["path"].strip()
            full = os.path.join(fid_root, rel)
            try:
                with Image.open(full) as im:
                    W, H = im.size
            except Exception:
                continue
            boxes, names = [], []
            ann_path = os.path.splitext(full)[0] + ".json"
            if os.path.isfile(ann_path):
                with open(ann_path) as af:
                    ann = json.load(af)
                for reg in ann.get("regions", []):
                    sa = reg.get("shape_attributes", {})
                    ra = reg.get("region_attributes", {})
                    if sa.get("name") != "rect":
                        continue
                    if ra.get("region_provenance", "original") != "altered":
                        continue
                    x, y = float(sa.get("x", 0)), float(sa.get("y", 0))
                    w, h = float(sa.get("width", 0)), float(sa.get("height", 0))
                    nb = _clip_norm(x, y, x + w, y + h, W, H)
                    if nb:
                        boxes.append(nb)
                        names.append(ra.get("field_name", "unknown"))
            is_attack = row["is_attack"].strip().lower() == "true"
            rows.append({
                "image_id": f"fid/{os.path.splitext(rel)[0]}",
                "image_path": os.path.relpath(full, data_root),
                "image_hw": [int(H), int(W)],
                "domain": "fid",
                "method": (row.get("attack_type") or "none").strip()
                if is_attack else "bonafide",
                "label": "manipulated" if is_attack else "pristine",
                "gt_boxes_norm": boxes,
                "gt_field_names": names,
            })
    return rows


def _normalise_row(row: dict) -> dict | None:
    """Convert a v2 SFT JSONL row into the canonical schema. Returns None if row
    is malformed (missing image, missing domain, etc.)."""
    img = row.get("image")
    if not img:
        return None
    H, W = row.get("image_hw", [0, 0])
    if not H or not W:
        # fall back to opening the image, but cheap path: probe with PIL
        try:
            from PIL import Image
            with Image.open(img) as im:
                W, H = im.size
        except Exception:
            return None

    # v2 SFT stores gt_boxes in Qwen-VL grounding-token coords [0, 1000]
    # (NOT pixel xyxy, NOT [0,1] normalised). Divide by 1000 to get [0,1].
    # Heuristic: max ≤ 1.5 → already [0,1]; max ≤ 1100 → [0,1000]; else pixel.
    gt_boxes = row.get("gt_boxes") or []
    boxes_norm: list[list[float]] = []
    if gt_boxes and isinstance(gt_boxes[0],
                               (list, tuple)) and len(gt_boxes[0]) == 4:
        max_coord = max(max(b) for b in gt_boxes)
        if max_coord <= 1.5:
            divx = divy = 1.0
        elif max_coord <= 1100:
            divx = divy = 1000.0
        else:
            divx, divy = float(W), float(H)
        for b in gt_boxes:
            x0 = max(0.0, float(b[0]) / divx)
            y0 = max(0.0, float(b[1]) / divy)
            x1 = min(1.0, float(b[2]) / divx)
            y1 = min(1.0, float(b[3]) / divy)
            if x1 > x0 and y1 > y0:
                boxes_norm.append([x0, y0, x1, y1])

    label = "manipulated" if boxes_norm else "pristine"

    # FID rows sometimes carry field_name array
    field_names = row.get("gt_field_names") or row.get("field_names") or []
    # Method tag (e.g. 'digital_3' for FID, 'stefann' for OSTF)
    method = row.get("method") or row.get("attack_type") or "none"

    image_id = row.get("id") or os.path.splitext(os.path.basename(img))[0]

    return {
        "image_id": image_id,
        "image_path": img,
        "image_hw": [int(H), int(W)],
        "domain": row.get("domain", "unknown"),
        "method": method,
        "label": label,
        "gt_boxes_norm": boxes_norm,
        "gt_field_names": field_names,
    }


def load_canonical(in_jsonl: str) -> list[dict]:
    out = []
    n_skipped = 0
    with open(in_jsonl) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                n_skipped += 1
                continue
            norm = _normalise_row(row)
            if norm is None:
                n_skipped += 1
                continue
            out.append(norm)
    if n_skipped:
        print(f"  (skipped {n_skipped} malformed rows)", file=sys.stderr)
    return out


def main():
    ap = argparse.ArgumentParser()
    splits = os.path.join(DATA_ROOT, "splits")
    ap.add_argument("--source", choices=["datasets", "sft_jsonl"],
                    default="datasets")
    ap.add_argument("--data_root", default=DATA_ROOT)
    ap.add_argument("--ostf_root", default=os.path.join(DATA_ROOT, "OSTF"))
    ap.add_argument("--fid_root", default=os.path.join(DATA_ROOT, "FantasyID"))
    ap.add_argument("--train_in", default=None,
                    help="--source sft_jsonl: stage-1 SFT train JSONL")
    ap.add_argument("--test_in", default=None,
                    help="--source sft_jsonl: stage-1 SFT test JSONL")
    ap.add_argument("--train_out",
                    default=os.path.join(splits, "canonical_train.jsonl"))
    ap.add_argument("--val_out", default=os.path.join(splits, "canonical_val.jsonl"))
    ap.add_argument("--test_out",
                    default=os.path.join(splits, "canonical_test.jsonl"))
    ap.add_argument("--val_frac", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.source == "datasets":
        train_rows = (rows_from_ostf(args.ostf_root, "train", args.data_root) +
                      rows_from_fid(args.fid_root, "train", args.data_root))
        test_rows = (rows_from_ostf(args.ostf_root, "test", args.data_root) +
                     rows_from_fid(args.fid_root, "test", args.data_root))
    else:
        if not (args.train_in and args.test_in):
            ap.error("--source sft_jsonl needs --train_in and --test_in")
        print(f"[build] Loading train from {args.train_in}")
        train_rows = load_canonical(args.train_in)
        print(f"[build] Loading test from {args.test_in}")
        test_rows = load_canonical(args.test_in)
    print(f"[build]   {len(train_rows)} train rows, {len(test_rows)} test rows")

    # Seeded val split (stratified by domain + label so OSTF/FID and
    # pristine/manipulated proportions are preserved)
    rng = np.random.default_rng(args.seed)
    by_strata: dict[tuple[str, str], list[dict]] = {}
    for r in train_rows:
        key = (r["domain"], r["label"])
        by_strata.setdefault(key, []).append(r)

    train_final, val_final = [], []
    for key, rows in by_strata.items():
        idx = np.arange(len(rows))
        rng.shuffle(idx)
        n_val = min(len(rows) - 1,
                    max(1, int(round(len(rows) * args.val_frac))))
        val_idx = set(idx[:n_val].tolist())
        for i, r in enumerate(rows):
            if i in val_idx:
                val_final.append(r)
            else:
                train_final.append(r)
        print(f"[build]   strata {key}: train={len(rows)-n_val} val={n_val}")

    print(
        f"[build] Final: train={len(train_final)} val={len(val_final)} test={len(test_rows)}"
    )

    for path, rows in [
        (args.train_out, train_final),
        (args.val_out, val_final),
        (args.test_out, test_rows),
    ]:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        print(f"[build] wrote {len(rows)} rows -> {path}")

    # Per-split breakdown report
    print("\n=== Breakdown ===")
    for name, rows in [("train", train_final), ("val", val_final),
                       ("test", test_rows)]:
        from collections import Counter
        dom = Counter(r["domain"] for r in rows)
        lab = Counter(r["label"] for r in rows)
        meth = Counter(r["method"] for r in rows).most_common(8)
        print(
            f"  {name}: n={len(rows)}  domains={dict(dom)}  labels={dict(lab)}"
        )
        print(f"        top methods: {meth}")


if __name__ == "__main__":
    main()
