"""Build (img_path, bbox, label) CSV for SuspicionRPN training.

Walks the FID and OSTF TRAIN evidence caches written by
generate_ostf_evidence.py / generate_fantasyid_evidence.py
(evidence_cache.json) and emits one row per candidate region. Label = 1 if region is altered/manipulated, else 0.

OSTF schema: region["label"] in {0, 1}.
FID  schema: region["provenance"] in {"altered", "original"}.

Output CSV columns:
    source,split,img_path,x0,y0,x1,y1,label,region_idx

Usage:
    python -m bmvc_v4.tools.build_suspicion_dataset \
        --ostf-root data/OSTF \
        --fid-root  data/FantasyID \
        --out       artifacts/suspicion_dataset.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import random
from pathlib import Path
from typing import Iterable

LOG = logging.getLogger("build_suspicion_dataset")

_DATA = Path(os.environ.get("TAMPERLENS_DATA", "data"))
DEFAULT_OSTF = _DATA / "OSTF"
DEFAULT_FID = _DATA / "FantasyID"
CACHE_NAME = os.environ.get("TAMPERLENS_EVIDENCE_CACHE", "evidence_cache.json")


# --------------------------------------------------------------------------- #
def iter_ostf(root: Path) -> Iterable[dict]:
    cache_path = root / CACHE_NAME
    cache = json.loads(cache_path.read_text())
    LOG.info("OSTF: %d images in %s", len(cache), cache_path)
    for rel, entry in cache.items():
        abs_img = (root / rel).resolve()
        for idx, reg in enumerate(entry.get("regions", [])):
            bbox = reg.get("bbox")
            if bbox is None or len(bbox) != 4:
                continue
            label = int(reg.get("label", 0))
            yield {
                "source": "ostf",
                "split": "train",  # OSTF cache is the train split
                "img_path": str(abs_img),
                "x0": int(bbox[0]),
                "y0": int(bbox[1]),
                "x1": int(bbox[2]),
                "y1": int(bbox[3]),
                "label": label,
                "region_idx": idx,
            }


def iter_fid(root: Path) -> Iterable[dict]:
    cache_path = root / CACHE_NAME
    cache = json.loads(cache_path.read_text())
    LOG.info("FID: %d images in %s", len(cache), cache_path)
    for rel, entry in cache.items():
        # Keep only train images for the training CSV; test images excluded
        # to avoid contaminating the downstream FID eval set.
        split = "train" if rel.startswith("train/") else "test"
        if split != "train":
            continue
        abs_img = (root / rel).resolve()
        for idx, reg in enumerate(entry.get("regions", [])):
            bbox = reg.get("bbox")
            if bbox is None or len(bbox) != 4:
                continue
            prov = reg.get("provenance", "original")
            label = 1 if prov == "altered" else 0
            yield {
                "source": "fid",
                "split": split,
                "img_path": str(abs_img),
                "x0": int(bbox[0]),
                "y0": int(bbox[1]),
                "x1": int(bbox[2]),
                "y1": int(bbox[3]),
                "label": label,
                "region_idx": idx,
            }


# --------------------------------------------------------------------------- #
def stratified_holdout(rows: list[dict], val_frac: float,
                       seed: int) -> list[dict]:
    """Assign each ROW a 'fold' field in {'train','val'} stratified by
    (source, img_path) so all regions of one image stay in the same fold."""
    by_img: dict[tuple[str, str], list[dict]] = {}
    for r in rows:
        key = (r["source"], r["img_path"])
        by_img.setdefault(key, []).append(r)

    images = list(by_img.keys())
    rng = random.Random(seed)
    rng.shuffle(images)
    n_val = max(1, int(round(len(images) * val_frac)))
    val_set = set(images[:n_val])

    for key, regs in by_img.items():
        fold = "val" if key in val_set else "train"
        for r in regs:
            r["fold"] = fold
    return rows


# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ostf-root", type=Path, default=DEFAULT_OSTF)
    ap.add_argument("--fid-root", type=Path, default=DEFAULT_FID)
    ap.add_argument(
        "--out",
        type=Path,
        default=Path("artifacts") / "suspicion_dataset.csv",
    )
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s")

    rows: list[dict] = []
    rows.extend(iter_ostf(args.ostf_root))
    rows.extend(iter_fid(args.fid_root))

    rows = stratified_holdout(rows, val_frac=args.val_frac, seed=args.seed)

    # report
    n_pos = sum(1 for r in rows if r["label"] == 1)
    n_neg = sum(1 for r in rows if r["label"] == 0)
    n_img = len({(r["source"], r["img_path"]) for r in rows})
    n_train = sum(1 for r in rows if r["fold"] == "train")
    n_val = sum(1 for r in rows if r["fold"] == "val")
    LOG.info(
        "Wrote %d rows from %d images (pos=%d, neg=%d, train=%d, val=%d)",
        len(rows),
        n_img,
        n_pos,
        n_neg,
        n_train,
        n_val,
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "source",
        "split",
        "fold",
        "img_path",
        "x0",
        "y0",
        "x1",
        "y1",
        "label",
        "region_idx",
    ]
    with args.out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})
    LOG.info("CSV -> %s", args.out)


if __name__ == "__main__":
    main()
