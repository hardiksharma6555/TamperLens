"""Smoke test for :mod:`bmvc_v4.tools.dinov3_rank`.

Loads three representative FantasyID images (one bonafide scan, one
digital_3 attack, one facedancer attack), uses the bundled JSON region
annotations as the candidate OCR regions, runs ``DINOv3Ranker.rank``
and prints the top-3 suspicious regions per image.

Run from the repository root:
    python -m bmvc_v4.tools.test_dinov3_rank
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np


THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR.parent.parent))  # repo root

from bmvc_v4.tools.dinov3_rank import DINOv3Ranker  # noqa: E402

FID_ROOT = Path(os.environ.get("TAMPERLENS_DATA", "data")) / "FantasyID" / "test"
SAMPLES = [
    ("bonafide", FID_ROOT / "bonafide" / "scan" /
     "chinese2-flickr_F_16745558933_a3f9fe2bc9_k.jpg"),
    ("digital_3",
     FID_ROOT / "attack" / "digital_3" / "scan" / "arabic-003_03.jpg"),
    ("facedancer", FID_ROOT / "attack" / "facedancer" / "scan" /
     "chinese2-flickr_F_16745558933_a3f9fe2bc9_k.jpg"),
]


def _regions_from_json(json_path: Path):
    """Convert FantasyID VIA-style annotations to ``[{bbox, field_name}]``."""
    if not json_path.exists():
        return []
    data = json.loads(json_path.read_text())
    out = []
    for r in data.get("regions", []):
        s = r.get("shape_attributes", {})
        a = r.get("region_attributes", {})
        if s.get("name") != "rect":
            continue
        x, y, w, h = s["x"], s["y"], s["width"], s["height"]
        out.append({
            "bbox": [int(x), int(y), int(x + w),
                     int(y + h)],
            "field_name": a.get("field_name", "unknown"),
        })
    return out


def main() -> int:
    ranker = DINOv3Ranker()
    print(f"[ranker] backend={ranker.backend} grid={ranker.grid} "
          f"patch={ranker.patch_size} device={ranker.device}")

    for label, img_path in SAMPLES:
        if not img_path.exists():
            print(f"[skip] {label}: {img_path} missing")
            continue
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"[skip] {label}: cv2 could not decode {img_path}")
            continue
        regions = _regions_from_json(img_path.with_suffix(".json"))
        if not regions:
            print(f"[skip] {label}: no regions in JSON sidecar")
            continue

        t0 = time.time()
        ranked = ranker.rank(img, regions)
        dt = (time.time() - t0) * 1000.0

        print(f"\n=== {label} | {img_path.name} | "
              f"{img.shape[1]}x{img.shape[0]} | "
              f"{len(regions)} regions | {dt:.1f} ms ===")
        for i, r in enumerate(ranked[:3]):
            x0, y0, x1, y1 = r["bbox"]
            print(f"  top{i+1}: field={r.get('field_name','?'):<10s} "
                  f"bbox=({x0},{y0},{x1},{y1}) "
                  f"suspicion={r['suspicion']:.4f}")
        scores = np.array([r["suspicion"] for r in ranked])
        print(f"  stats: min={scores.min():.4f} median="
              f"{np.median(scores):.4f} max={scores.max():.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
