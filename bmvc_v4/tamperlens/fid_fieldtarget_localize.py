"""FID field-target localizer (field-type prior baseline).

FantasyID manipulations target name / date / face fields. This baseline runs
the image-only region proposer (FantasyID/localization/m1_proposer.py via
pipeline.propose_regions) on each test card and flags every proposed region
whose slot type is one of those attack-target types (faces, date values,
year slices, name lines). It is a high-recall prior: it also flags untampered
fields of the same type and emits boxes on pristine cards. Choosing which
field is tampered is the job of the per-line selection model (lineselect.py).

Usage:
    python -m bmvc_v4.tamperlens.fid_fieldtarget_localize \
        --gt data/splits/canonical_test.jsonl \
        --preds outputs/preds_fid_fieldtarget.jsonl \
        --metrics outputs/metrics_fid_fieldtarget.json
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from bmvc_v4.tamperlens import pipeline as P
from bmvc_v4.tamperlens.run_tamperlens import image_path_for

TARGET_SLOTS = {"face", "date_value", "year", "name_header", "dob_header",
                "doi_header", "doe_header"}


def main():
    data = os.environ.get("TAMPERLENS_DATA", "data")
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", default=os.path.join(data, "splits",
                                                 "canonical_test.jsonl"))
    ap.add_argument("--data-root", default=data)
    ap.add_argument("--preds",
                    default=os.path.join("outputs",
                                         "preds_fid_fieldtarget.jsonl"))
    ap.add_argument("--metrics",
                    default=os.path.join("outputs",
                                         "metrics_fid_fieldtarget.json"))
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.preds)), exist_ok=True)
    rows = [json.loads(l) for l in open(args.gt) if l.strip()]
    rows = [g for g in rows if g.get("domain") == "fid"][:args.limit]
    n = 0
    with open(args.preds, "w") as out:
        for g in rows:
            ipath = image_path_for(g, args.data_root)
            try:
                regs = P.propose_regions(ipath)
                status = "ok"
            except Exception as e:
                sys.stderr.write(f"ERR {g['image_id']}: {e}\n")
                regs, status = [], "error"
            boxes = [
                r["bbox_norm"] for r in regs
                if str(r.get("slot_type", "")).lower() in TARGET_SLOTS
            ]
            out.write(
                json.dumps({
                    "image_id": g["image_id"],
                    "label": "manipulated" if boxes else "pristine",
                    "score": 0.9 if boxes else 0.1,
                    "boxes": boxes,
                    "box_scores": [0.9] * len(boxes),
                    "mask": None,
                    "status": status,
                    "n_regions": len(regs),
                }) + "\n")
            n += 1
    print(f"wrote {n} FID predictions -> {args.preds}")
    subprocess.run([
        sys.executable,
        str(REPO / "bmvc_v4" / "fair_bench" / "eval_unified.py"), "--preds",
        args.preds, "--gt", args.gt, "--out", args.metrics,
        "--method_name", "fid_fieldtarget"
    ],
                   check=True)


if __name__ == "__main__":
    main()
