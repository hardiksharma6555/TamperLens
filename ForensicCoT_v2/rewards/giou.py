"""GIoU between two box sets with Hungarian matching.

Boxes are [x0, y0, x1, y1] in any consistent units (we use [0,1000]).
"""
import numpy as np
from scipy.optimize import linear_sum_assignment


def _box_area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def iou(a, b):
    ix0 = max(a[0], b[0])
    iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2])
    iy1 = min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    union = _box_area(a) + _box_area(b) - inter
    return inter / union if union > 0 else 0.0


def giou(a, b):
    """Generalized IoU. Returns value in [-1, 1]."""
    inter_x0 = max(a[0], b[0])
    inter_y0 = max(a[1], b[1])
    inter_x1 = min(a[2], b[2])
    inter_y1 = min(a[3], b[3])
    inter = max(0.0, inter_x1 - inter_x0) * max(0.0, inter_y1 - inter_y0)
    area_a = _box_area(a)
    area_b = _box_area(b)
    union = area_a + area_b - inter
    if union <= 0:
        return -1.0
    iou_val = inter / union
    enc_x0 = min(a[0], b[0])
    enc_y0 = min(a[1], b[1])
    enc_x1 = max(a[2], b[2])
    enc_y1 = max(a[3], b[3])
    enc = max(0.0, enc_x1 - enc_x0) * max(0.0, enc_y1 - enc_y0)
    if enc <= 0:
        return iou_val
    return iou_val - (enc - union) / enc


def hungarian_giou(pred_boxes, gt_boxes):
    """Mean GIoU after one-to-one matching.

    If counts differ, unmatched preds/gts contribute -1.0 (worst-case GIoU)
    so the reward penalizes both over- and under-prediction.
    Empty pred & empty gt -> returns 1.0 (perfect).
    """
    if not pred_boxes and not gt_boxes:
        return 1.0
    if not pred_boxes or not gt_boxes:
        # one side empty: per-element penalty -1
        return -1.0
    P = len(pred_boxes)
    G = len(gt_boxes)
    cost = np.zeros((P, G))
    for i, p in enumerate(pred_boxes):
        for j, g in enumerate(gt_boxes):
            cost[i, j] = -giou(p, g)  # minimize negative giou
    ri, ci = linear_sum_assignment(cost)
    matched = [-cost[i, j] for i, j in zip(ri, ci)]
    n_unmatched = max(P, G) - len(matched)
    total = sum(matched) + n_unmatched * (-1.0)
    return total / max(P, G)


if __name__ == "__main__":
    a = [100, 100, 200, 200]
    b = [150, 150, 250, 250]
    print("iou", iou(a, b), "giou", giou(a, b))
    print("hungarian",
          hungarian_giou([a, [300, 300, 400, 400]], [b, [310, 310, 410, 410]]))
    print("empty/empty", hungarian_giou([], []))
    print("empty/nonempty", hungarian_giou([], [a]))
