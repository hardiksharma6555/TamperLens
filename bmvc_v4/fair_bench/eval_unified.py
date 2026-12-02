#!/usr/bin/env python3
"""Unified evaluation harness for the fair-comparison benchmark.

Reads a method's predictions JSONL (uniform schema below) plus the
canonical_test.jsonl GT, and emits a single metrics JSON with detection,
region-level and pixel-level localisation metrics.

Preds JSONL schema (must be identical for every method):
  {
    "image_id":   str,                         # match GT image_id
    "label":      "pristine"|"manipulated",
    "score":      float in [0,1],              # confidence in manipulated
    "boxes":      [[x0,y0,x1,y1], ...],        # normalised [0,1] xyxy
    "box_scores": [float, ...],                # OPTIONAL, per-box
    "mask":       str | null                   # OPTIONAL path to PNG mask
  }

GT JSONL schema (from build_canonical_split.py):
  {
    "image_id":   str,
    "image_path": str,
    "image_hw":   [H, W],
    "domain":     "ostf"|"fid",
    "method":     str,
    "label":      "pristine"|"manipulated",
    "gt_boxes_norm": [[x0,y0,x1,y1], ...],
    "gt_field_names": [...]
  }

Outputs (single JSON):
{
  "method":        "<name>",
  "n_samples":     int,
  "cls":           {accuracy, f1_pristine, f1_manipulated, avg_f1, weighted_f1},
  "loc":           {per_region: {f1_at_0.5, miou, f1_at_0.75},
                    per_pixel:  {f1_at_0.5, auc}},
  "per_dataset":   {"ostf": {...}, "fid": {...}},
  "per_method":    {<method_tag>: {...}}
}
"""

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np


# ------------------------------------------------------------------ box ops
def iou_xyxy(a, b) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    a_area = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    b_area = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    union = a_area + b_area - inter
    return inter / union if union > 0 else 0.0


def hungarian_match(pred_boxes, gt_boxes):
    """Return list of (pred_idx, gt_idx, iou) matched pairs via Hungarian
    on 1-IoU cost (only entries with IoU > 0 are returned)."""
    if not pred_boxes or not gt_boxes:
        return []
    try:
        from scipy.optimize import linear_sum_assignment
    except ImportError:
        # greedy fallback
        used = set()
        pairs = []
        for p_idx, p in enumerate(pred_boxes):
            best_iou, best_g = 0.0, -1
            for g_idx, g in enumerate(gt_boxes):
                if g_idx in used:
                    continue
                v = iou_xyxy(p, g)
                if v > best_iou:
                    best_iou, best_g = v, g_idx
            if best_g >= 0:
                used.add(best_g)
                pairs.append((p_idx, best_g, best_iou))
        return pairs

    n_p, n_g = len(pred_boxes), len(gt_boxes)
    cost = np.full((n_p, n_g), 1.0)
    for i, p in enumerate(pred_boxes):
        for j, g in enumerate(gt_boxes):
            cost[i, j] = 1.0 - iou_xyxy(p, g)
    row_ind, col_ind = linear_sum_assignment(cost)
    pairs = []
    for r, c in zip(row_ind, col_ind):
        iou = 1.0 - cost[r, c]
        pairs.append((int(r), int(c), float(iou)))
    return pairs


# --------------------------------------------------------------- per-image
def per_image_loc(pred_boxes, gt_boxes):
    """Returns dict of per-image localisation stats."""
    if not gt_boxes:
        # negative sample: any pred is FP for localisation purposes
        return {
            "f1_50": 0.0 if pred_boxes else 1.0,
            "f1_75": 0.0 if pred_boxes else 1.0,
            "miou": 0.0,
            "iou_count": 0,
            "tp_50": 0,
            "tp_75": 0,
            "fp_50": len(pred_boxes),
            "fp_75": len(pred_boxes),
            "fn_50": 0,
            "fn_75": 0,
        }
    pairs = hungarian_match(pred_boxes, gt_boxes)
    ious = [iou for _, _, iou in pairs]
    tp_50 = sum(1 for iou in ious if iou >= 0.5)
    tp_75 = sum(1 for iou in ious if iou >= 0.75)
    fp_50 = len(pred_boxes) - tp_50
    fp_75 = len(pred_boxes) - tp_75
    fn_50 = len(gt_boxes) - tp_50
    fn_75 = len(gt_boxes) - tp_75
    miou = float(np.mean(ious)) if ious else 0.0
    return {
        "f1_50": None,
        "f1_75": None,  # aggregated, not per-image
        "miou": miou,
        "iou_count": len(ious),
        "tp_50": tp_50,
        "tp_75": tp_75,
        "fp_50": fp_50,
        "fp_75": fp_75,
        "fn_50": fn_50,
        "fn_75": fn_75,
    }


# ---------------------------------------------------------- pixel metrics
def rasterize_boxes(boxes, scores, H=128, W=128):
    """Rasterise boxes (normalised xyxy) into a [0,1] score map of HxW."""
    out = np.zeros((H, W), dtype=np.float32)
    if not boxes:
        return out
    if scores is None:
        scores = [1.0] * len(boxes)
    for (x0, y0, x1, y1), s in zip(boxes, scores):
        ix0 = max(0, int(round(x0 * W)))
        iy0 = max(0, int(round(y0 * H)))
        ix1 = min(W, int(round(x1 * W)))
        iy1 = min(H, int(round(y1 * H)))
        if ix1 > ix0 and iy1 > iy0:
            out[iy0:iy1, ix0:ix1] = np.maximum(out[iy0:iy1, ix0:ix1], s)
    return out


def pixel_f1_auc(pred_score_map, gt_mask):
    """Returns (f1@0.5, AUC) for binary pixel maps."""
    pred_bin = (pred_score_map >= 0.5).astype(np.uint8).flatten()
    gt_bin = (gt_mask > 0).astype(np.uint8).flatten()
    tp = int(np.sum((pred_bin == 1) & (gt_bin == 1)))
    fp = int(np.sum((pred_bin == 1) & (gt_bin == 0)))
    fn = int(np.sum((pred_bin == 0) & (gt_bin == 1)))
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    # AUC (only meaningful when gt has both classes)
    auc = None
    if gt_bin.sum() and gt_bin.sum() < gt_bin.size:
        try:
            from sklearn.metrics import roc_auc_score
            auc = float(roc_auc_score(gt_bin, pred_score_map.flatten()))
        except Exception:
            auc = None
    return f1, auc


# ----------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", required=True)
    ap.add_argument("--gt",
                    default=os.path.join(
                        os.environ.get("TAMPERLENS_DATA", "data"), "splits",
                        "canonical_test.jsonl"))
    ap.add_argument("--method_name", default="unnamed")
    ap.add_argument("--mask_hw", type=int, default=128)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    # Load GT into image_id -> row map
    gt_by_id = {}
    with open(args.gt) as f:
        for line in f:
            r = json.loads(line)
            gt_by_id[r["image_id"]] = r

    n = 0
    n_error_rows = 0
    cls_confusion = defaultdict(int)
    per_dataset = defaultdict(
        lambda: {
            "loc_pairs": [],
            "tp50": 0,
            "fp50": 0,
            "fn50": 0,
            "tp75": 0,
            "fp75": 0,
            "fn75": 0,
            "pix_f1": [],
            "pix_auc": [],
            "cls_confusion": defaultdict(int)
        })
    per_method = defaultdict(
        lambda: {
            "loc_pairs": [],
            "tp50": 0,
            "fp50": 0,
            "fn50": 0,
            "tp75": 0,
            "fp75": 0,
            "fn75": 0,
            "pix_f1": [],
            "pix_auc": [],
            "cls_confusion": defaultdict(int)
        })
    global_loc_pairs = []
    tp50 = fp50 = fn50 = 0
    tp75 = fp75 = fn75 = 0
    pix_f1_all, pix_auc_all = [], []

    with open(args.preds) as f:
        for line in f:
            try:
                p = json.loads(line)
            except json.JSONDecodeError:
                continue
            iid = p.get("image_id")
            gt = gt_by_id.get(iid)
            if gt is None:
                continue
            if p.get("status") == "error":
                n_error_rows += 1
                continue
            n += 1
            gt_label = gt["label"]
            pred_label = p.get("label", "pristine")
            cls_confusion[(gt_label, pred_label)] += 1

            domain = gt["domain"]
            method = gt["method"]
            per_dataset[domain]["cls_confusion"][(gt_label, pred_label)] += 1
            per_method[f"{domain}/{method}"]["cls_confusion"][(
                gt_label, pred_label)] += 1

            pred_boxes = p.get("boxes", []) or []
            box_scores = p.get("box_scores")
            gt_boxes = gt.get("gt_boxes_norm", [])

            # Per-image loc stats
            im = per_image_loc(pred_boxes, gt_boxes)
            for thr_key, t in [("50", "tp50"), ("75", "tp75")]:
                tp_thr = im[f"tp_{thr_key}"]
                fp_thr = im[f"fp_{thr_key}"]
                fn_thr = im[f"fn_{thr_key}"]
                if thr_key == "50":
                    tp50 += tp_thr
                    fp50 += fp_thr
                    fn50 += fn_thr
                    per_dataset[domain]["tp50"] += tp_thr
                    per_dataset[domain]["fp50"] += fp_thr
                    per_dataset[domain]["fn50"] += fn_thr
                    per_method[f"{domain}/{method}"]["tp50"] += tp_thr
                    per_method[f"{domain}/{method}"]["fp50"] += fp_thr
                    per_method[f"{domain}/{method}"]["fn50"] += fn_thr
                else:
                    tp75 += tp_thr
                    fp75 += fp_thr
                    fn75 += fn_thr
                    per_dataset[domain]["tp75"] += tp_thr
                    per_dataset[domain]["fp75"] += fp_thr
                    per_dataset[domain]["fn75"] += fn_thr
                    per_method[f"{domain}/{method}"]["tp75"] += tp_thr
                    per_method[f"{domain}/{method}"]["fp75"] += fp_thr
                    per_method[f"{domain}/{method}"]["fn75"] += fn_thr

            if im["iou_count"] > 0:
                pairs_ious = []
                # gather from per_image_loc by re-running match
                pairs = hungarian_match(pred_boxes, gt_boxes)
                pairs_ious = [iou for _, _, iou in pairs]
                global_loc_pairs.extend(pairs_ious)
                per_dataset[domain]["loc_pairs"].extend(pairs_ious)
                per_method[f"{domain}/{method}"]["loc_pairs"].extend(
                    pairs_ious)

            # Pixel metrics — prefer real mask if provided
            mask_path = p.get("mask")
            score_map = None
            if mask_path and os.path.isfile(mask_path):
                try:
                    from PIL import Image as _PILImage
                    m = np.array(_PILImage.open(mask_path).convert("L"))
                    if m.shape != (args.mask_hw, args.mask_hw):
                        # nearest-neighbour resize to mask_hw
                        from PIL import Image as _PIL
                        m_pil = _PIL.fromarray(m).resize(
                            (args.mask_hw, args.mask_hw), _PIL.NEAREST)
                        m = np.array(m_pil)
                    score_map = (m.astype(np.float32) / 255.0)
                except Exception:
                    score_map = None
            if score_map is None:
                score_map = rasterize_boxes(pred_boxes, box_scores,
                                            args.mask_hw, args.mask_hw)
            gt_mask = rasterize_boxes(gt_boxes, None, args.mask_hw,
                                      args.mask_hw)
            pf1, pauc = pixel_f1_auc(score_map, gt_mask)
            pix_f1_all.append(pf1)
            per_dataset[domain]["pix_f1"].append(pf1)
            per_method[f"{domain}/{method}"]["pix_f1"].append(pf1)
            if pauc is not None:
                pix_auc_all.append(pauc)
                per_dataset[domain]["pix_auc"].append(pauc)
                per_method[f"{domain}/{method}"]["pix_auc"].append(pauc)

    def cls_metrics(conf):
        tn = conf[("pristine", "pristine")]
        fp = conf[("pristine", "manipulated")]
        fn = conf[("manipulated", "pristine")]
        tp = conf[("manipulated", "manipulated")]
        total = max(tn + fp + fn + tp, 1)
        acc = (tn + tp) / total

        def _f1(_tp, _fp, _fn):
            pr = _tp / max(_tp + _fp, 1)
            rc = _tp / max(_tp + _fn, 1)
            return 2 * pr * rc / max(pr + rc, 1e-9)

        f1_m = _f1(tp, fp, fn)
        f1_p = _f1(tn, fn, fp)
        avg = 0.5 * (f1_m + f1_p)
        # weighted F1 (per DeepID-style)
        n_pos = tp + fn
        n_neg = tn + fp
        w_f1 = (n_pos * f1_m + n_neg * f1_p) / max(n_pos + n_neg, 1)
        return {
            "accuracy": acc,
            "f1_pristine": f1_p,
            "f1_manipulated": f1_m,
            "avg_f1": avg,
            "weighted_f1": w_f1
        }

    def loc_metrics(tp, fp, fn, pairs):
        pr = tp / max(tp + fp, 1)
        rc = tp / max(tp + fn, 1)
        f1 = 2 * pr * rc / max(pr + rc, 1e-9)
        miou = float(np.mean(pairs)) if pairs else 0.0
        return {"f1_at_0.5": f1, "miou": miou, "precision": pr, "recall": rc}

    cls_block = cls_metrics(cls_confusion)
    loc_block = {
        "per_region": {
            "f1_at_0.5":
            loc_metrics(tp50, fp50, fn50, global_loc_pairs)["f1_at_0.5"],
            "miou":
            float(np.mean(global_loc_pairs)) if global_loc_pairs else 0.0,
            "f1_at_0.75":
            loc_metrics(tp75, fp75, fn75, global_loc_pairs)["f1_at_0.5"],
        },
        "per_pixel": {
            "f1_at_0.5": float(np.mean(pix_f1_all)) if pix_f1_all else 0.0,
            "auc": float(np.mean(pix_auc_all)) if pix_auc_all else None,
        },
    }
    per_dataset_block = {}
    for d, dd in per_dataset.items():
        per_dataset_block[d] = {
            "cls": cls_metrics(dd["cls_confusion"]),
            "loc_per_region": {
                "f1_at_0.5":
                loc_metrics(dd["tp50"], dd["fp50"], dd["fn50"],
                            dd["loc_pairs"])["f1_at_0.5"],
                "miou":
                float(np.mean(dd["loc_pairs"])) if dd["loc_pairs"] else 0.0,
                "f1_at_0.75":
                loc_metrics(dd["tp75"], dd["fp75"], dd["fn75"],
                            dd["loc_pairs"])["f1_at_0.5"],
            },
            "loc_per_pixel": {
                "f1_at_0.5":
                float(np.mean(dd["pix_f1"])) if dd["pix_f1"] else 0.0,
                "auc":
                float(np.mean(dd["pix_auc"])) if dd["pix_auc"] else None,
            },
            "n_samples": sum(dd["cls_confusion"].values()),
        }
    per_method_block = {}
    for m, dd in per_method.items():
        per_method_block[m] = {
            "n":
            sum(dd["cls_confusion"].values()),
            "cls_avg_f1":
            cls_metrics(dd["cls_confusion"])["avg_f1"],
            "loc_f1_at_0.5":
            loc_metrics(dd["tp50"], dd["fp50"], dd["fn50"],
                        dd["loc_pairs"])["f1_at_0.5"],
            "loc_miou":
            float(np.mean(dd["loc_pairs"])) if dd["loc_pairs"] else 0.0,
            "loc_pixel_f1":
            float(np.mean(dd["pix_f1"])) if dd["pix_f1"] else 0.0,
        }

    out = {
        "method": args.method_name,
        "n_samples": n,
        "cls": cls_block,
        "loc": loc_block,
        "per_dataset": per_dataset_block,
        "per_method": per_method_block,
    }

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[eval_unified] wrote {args.out}")
    if n_error_rows:
        print(f"  WARNING: skipped {n_error_rows} prediction rows with status=error")
    print(f"  n={n}  cls.avg_f1={cls_block['avg_f1']:.4f}  "
          f"loc.f1@0.5={loc_block['per_region']['f1_at_0.5']:.4f}  "
          f"loc.mIoU={loc_block['per_region']['miou']:.4f}")


def cls_metrics_global(conf):
    """Public helper for ad-hoc use."""
    return None  # placeholder; main() uses local function


if __name__ == "__main__":
    main()
