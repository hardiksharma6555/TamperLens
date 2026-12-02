"""Composite reward for ForensicCoT-v2 GRPO.

Total reward per response =
   0.8 * r_acc
 + 1.2 * r_giou
 + 1.0 * r_mask
 + 0.3 * r_count
 + 0.3 * r_fmt
 + 0.4 * r_cot_ground
 + 0.2 * r_cot_evidence

All sub-rewards are in [-1, 1] approximately; total is in roughly [-3, 4.2].
"""
import re
from .parser import parse_response
from .giou import hungarian_giou
from .mask import reward_mask

EVIDENCE_KEYWORDS = ("ela", "srm", "crnv", "noise", "font", "baseline",
                     "stroke", "overprint", "ringing", "boundary")


def _r_acc(parsed, gt_label):
    if parsed["label"] == gt_label:
        return 1.0
    if parsed["label"] == "unknown":
        return -0.2
    return 0.0


def _r_giou(parsed, gt_boxes, gt_label):
    pred = parsed["boxes"]
    if gt_label == "authentic":
        # correct refusal -> 0; FP boxes -> -0.3 each (capped at -1)
        if not pred:
            return 0.0
        return max(-1.0, -0.3 * len(pred))
    return hungarian_giou(pred, gt_boxes)


def _r_mask(parsed, gt_boxes, gt_label):
    if gt_label == "authentic":
        if not parsed["boxes"]:
            return 1.0
        return 0.0
    pred = parsed["boxes"]
    confs = [1.0] * len(
        pred)  # SFT-trained model emits boxes without conf; treat all as 1
    return reward_mask(pred, confs, gt_boxes, H=128, W=128, threshold=0.5)


def _r_count(parsed, gt_boxes):
    n_pred = len(parsed["boxes"])
    n_gt = len(gt_boxes)
    if n_gt == 0 and n_pred == 0:
        return 1.0
    diff = abs(n_pred - n_gt)
    denom = max(n_gt, 1)
    return max(0.0, 1.0 - diff / denom)


def _r_fmt(parsed):
    return 1.0 if parsed["is_format_valid"] else 0.0


def _r_cot_ground(parsed, candidate_boxes):
    """Cited regions in <think> overlap a predicted box at IoU >= 0.3.

    candidate_boxes is a list of dicts {"id":"R1","bbox":[...]} so we can
    look up where the cited region actually is.
    """
    cited = parsed["cited_region_ids"]
    pred = parsed["boxes"]
    if not cited:
        return 0.0
    if not pred:
        return 0.0
    cand_by_id = {c["id"]: c["bbox"] for c in candidate_boxes}
    hits = 0
    for rid in cited:
        gt_box = cand_by_id.get(rid)
        if gt_box is None:
            continue
        for pb in pred:
            # quick IoU
            ix0 = max(gt_box[0], pb[0])
            iy0 = max(gt_box[1], pb[1])
            ix1 = min(gt_box[2], pb[2])
            iy1 = min(gt_box[3], pb[3])
            inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
            a = (gt_box[2] - gt_box[0]) * (gt_box[3] - gt_box[1])
            b = (pb[2] - pb[0]) * (pb[3] - pb[1])
            iou = inter / (a + b - inter) if (a + b - inter) > 0 else 0
            if iou >= 0.3:
                hits += 1
                break
    return hits / len(cited)


def _r_cot_evidence(parsed):
    text = parsed["think"].lower()
    if not text:
        return 0.0
    n_kw = sum(1 for kw in EVIDENCE_KEYWORDS if kw in text)
    if n_kw == 0:
        return 0.0
    # Length penalty: -0.05 per 50 tokens past 200 (rough char proxy: 1 tok ~= 4 chars)
    n_tok_est = len(text) / 4
    length_pen = -0.05 * max(0, (n_tok_est - 200) // 50)
    return min(1.0, n_kw / 4) + length_pen


def composite_reward(text, gt_label, gt_boxes, candidate_boxes, weights=None):
    """Compute composite reward + per-component breakdown."""
    if weights is None:
        weights = dict(acc=0.8,
                       giou=1.2,
                       mask=1.0,
                       count=0.3,
                       fmt=0.3,
                       ground=0.4,
                       evid=0.2)
    parsed = parse_response(text)
    parts = {
        "acc": _r_acc(parsed, gt_label),
        "giou": _r_giou(parsed, gt_boxes, gt_label),
        "mask": _r_mask(parsed, gt_boxes, gt_label),
        "count": _r_count(parsed, gt_boxes),
        "fmt": _r_fmt(parsed),
        "ground": _r_cot_ground(parsed, candidate_boxes),
        "evid": _r_cot_evidence(parsed),
    }
    total = sum(weights[k] * v for k, v in parts.items())
    return total, parts, parsed


if __name__ == "__main__":
    sample = (
        "<think>\nStep 1 - R3, R4 outliers (SRM elevated).\n"
        "Step 2 - overprint artifacts.\nStep 3 - font drift.\n</think>\n"
        "<answer>\nmanipulated\n<regions>\n"
        "<|object_ref_start|>tampered_text<|object_ref_end|>"
        "<|box_start|>(266,685),(736,829)<|box_end|>\n</regions>\n</answer>")
    gt_boxes = [[260, 680, 740, 830]]
    candidate_boxes = [
        {
            "id": "R3",
            "bbox": [266, 685, 736, 829]
        },
        {
            "id": "R4",
            "bbox": [358, 167, 672, 304]
        },
    ]
    total, parts, _ = composite_reward(sample, "manipulated", gt_boxes,
                                       candidate_boxes)
    import json
    print("total=", round(total, 3))
    print(json.dumps(parts, indent=2, default=lambda x: round(x, 3)))
