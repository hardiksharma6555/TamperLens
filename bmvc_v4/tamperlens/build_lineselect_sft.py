"""Build SFT data for OCR-anchored per-line selection.

For each TRAIN image, enumerate candidate regions (SRM-sorted), render the
selection prompt, and set the target to the tampered region ids. Output JSONL:
    {"image_path", "prompt", "answer"}
for the stage-1 SFT trainer (ForensicCoT_v2/train/sft_stage1_qwen3vl.py,
not included in this repository).

The cache must be built on the TRAIN split with
generate_fantasyid_evidence.py (it holds the per-region tamper labels that
become the targets).

Usage:
    python -m bmvc_v4.tamperlens.build_lineselect_sft \
        --cache data/FantasyID/evidence_cache.json --root data/FantasyID \
        --split train --out outputs/sft_lineselect_fid.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from bmvc_v4.tamperlens.lineselect import (candidates_from_cache_entry,
                                           format_selection_prompt, sft_target)
from bmvc_v4.tamperlens.system_prompt import SYSTEM_PROMPT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--root",
                    required=True,
                    help="dataset root to prefix image keys")
    ap.add_argument("--split",
                    default="train",
                    help="key prefix filter, e.g. train")
    ap.add_argument("--out", required=True)
    ap.add_argument("--default-hw",
                    default="1977,3197",
                    help="fallback H,W when an image can't be opened for size")
    args = ap.parse_args()

    cache = json.load(open(args.cache))
    Hd, Wd = (int(x) for x in args.default_hw.split(","))
    n = pos = 0
    try:
        import cv2
        have_cv2 = True
    except Exception:
        have_cv2 = False

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as fp:
        for key, entry in cache.items():
            if args.split and not key.startswith(args.split):
                continue
            ipath = os.path.join(args.root, key)
            H, W = Hd, Wd
            if have_cv2 and os.path.exists(ipath):
                im = cv2.imread(ipath)
                if im is not None:
                    H, W = im.shape[:2]
            cands = candidates_from_cache_entry(entry, W, H)
            if not cands:
                continue
            ans = sft_target(cands)
            pos += int(ans.startswith("manipulated"))
            fp.write(
                json.dumps({
                    "image_path": ipath,
                    "system": SYSTEM_PROMPT,
                    "prompt": format_selection_prompt(cands),
                    "answer": ans,
                }) + "\n")
            n += 1
    print(f"[sft] wrote {n} samples ({pos} manipulated) -> {args.out}")


if __name__ == "__main__":
    main()
