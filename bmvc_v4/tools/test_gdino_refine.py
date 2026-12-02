"""Smoke test for GroundingDINORefiner.

Picks a FantasyID bonafide image with VIA-style region annotations, inflates each
GT bbox by 1.3x (simulating a loose VLM proposal), runs the refiner, and reports
mean IoU before vs after. A positive lift on the majority of fields validates
the wrapper.
"""

from __future__ import annotations

import glob
import json
import os
import sys
import time
from typing import List, Tuple

import cv2
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from bmvc_v4.tools.gdino_refine import GroundingDINORefiner, field_to_prompt  # noqa: E402

FID_ROOT = os.path.join(os.environ.get("TAMPERLENS_DATA", "data"), "FantasyID",
                        "train", "bonafide", "huawei")


def _iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    union = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1) + max(
        0.0, bx2 - bx1) * max(0.0, by2 - by1) - inter
    return float(inter / union) if union > 0 else 0.0


def _inflate(bbox, scale: float, W: int, H: int):
    x1, y1, x2, y2 = bbox
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    w, h = (x2 - x1) * scale, (y2 - y1) * scale
    return [
        max(0.0, cx - w / 2.0),
        max(0.0, cy - h / 2.0),
        min(float(W), cx + w / 2.0),
        min(float(H), cy + h / 2.0),
    ]


def _load_sample(jpg_path: str) -> Tuple[np.ndarray, List[dict]]:
    json_path = jpg_path.rsplit(".", 1)[0] + ".json"
    if not os.path.exists(json_path):
        return None, []
    image_bgr = cv2.imread(jpg_path)
    if image_bgr is None:
        return None, []
    ann = json.load(open(json_path))
    regions = []
    for r in ann.get("regions", []):
        sa = r.get("shape_attributes", {})
        ra = r.get("region_attributes", {})
        if sa.get("name") != "rect":
            continue
        x, y, w, h = sa.get("x"), sa.get("y"), sa.get("width"), sa.get(
            "height")
        if None in (x, y, w, h) or w <= 0 or h <= 0:
            continue
        regions.append({
            "gt": [float(x), float(y),
                   float(x + w),
                   float(y + h)],
            "field_name": ra.get("field_name", ""),
            "language": ra.get("language", ""),
        })
    return image_bgr, regions


def find_samples(n: int = 3) -> List[str]:
    paths = sorted(glob.glob(os.path.join(FID_ROOT, "*.jpg")))
    out = []
    for p in paths:
        j = p.rsplit(".", 1)[0] + ".json"
        if os.path.exists(j):
            out.append(p)
        if len(out) >= n:
            break
    return out


def main(num_images: int = 3, simulate_scale: float = 1.3) -> int:
    samples = find_samples(num_images)
    if not samples:
        print(f"[fail] no FID samples with .json found under {FID_ROOT}")
        return 1

    print(
        f"[info] loading GroundingDINORefiner (HF_HUB_OFFLINE={os.environ.get('HF_HUB_OFFLINE')})"
    )
    t0 = time.time()
    refiner = GroundingDINORefiner()
    print(
        f"[info] loaded {refiner.model_id} on {refiner.device} in {time.time() - t0:.1f}s"
    )

    all_before, all_after = [], []
    per_field = {}

    for img_path in samples:
        image_bgr, regions = _load_sample(img_path)
        if image_bgr is None or not regions:
            continue
        H, W = image_bgr.shape[:2]

        proposals = []
        for r in regions:
            coarse = _inflate(r["gt"], simulate_scale, W, H)
            prompt = field_to_prompt(r["field_name"] or "")
            proposals.append({
                "bbox": coarse,
                "text_prompt": prompt,
                "_gt": r["gt"],
                "_field": r["field_name"]
            })

        t0 = time.time()
        refined = refiner.refine_batch(image_bgr,
                                       [{
                                           "bbox": p["bbox"],
                                           "text_prompt": p["text_prompt"]
                                       } for p in proposals])
        dt = (time.time() - t0) / max(1, len(proposals))

        print(
            f"\n[image] {os.path.basename(img_path)} | {len(proposals)} regions | {dt * 1000:.0f} ms/region"
        )
        for p, r_out in zip(proposals, refined):
            iou_before = _iou(p["bbox"], p["_gt"])
            iou_after = _iou(r_out["bbox"], p["_gt"])
            all_before.append(iou_before)
            all_after.append(iou_after)
            per_field.setdefault(p["_field"], []).append(
                (iou_before, iou_after))
            flag = "+" if iou_after > iou_before else (
                "=" if abs(iou_after - iou_before) < 1e-6 else "-")
            print(
                f"  [{flag}] field={p['_field']!r:30s} prompt={p['text_prompt']!r:30s} "
                f"score={r_out['refine_score']:.2f} refined={r_out['refined']} "
                f"IoU {iou_before:.3f} -> {iou_after:.3f}")

    if not all_before:
        print("[fail] no regions processed")
        return 1

    before_mean = float(np.mean(all_before))
    after_mean = float(np.mean(all_after))
    lift = after_mean - before_mean
    wins = sum(1 for b, a in zip(all_before, all_after) if a > b + 1e-3)
    print(
        f"\n[summary] N={len(all_before)} | mean IoU {before_mean:.3f} -> {after_mean:.3f} "
        f"(lift {lift:+.3f}) | wins {wins}/{len(all_before)}")
    print("[summary] per-field mean lift:")
    for f, vals in sorted(per_field.items()):
        b = float(np.mean([v[0] for v in vals]))
        a = float(np.mean([v[1] for v in vals]))
        print(
            f"  {f!r:40s} N={len(vals):2d} {b:.3f} -> {a:.3f} ({a - b:+.3f})")

    return 0 if lift > -1e-3 else 2


if __name__ == "__main__":
    raise SystemExit(main())
