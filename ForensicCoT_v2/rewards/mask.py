"""Soft-mask rasterization + IoU vs GT mask.

Predicted boxes -> Gaussian-soft mask weighted by confidence.
Used both inside the GRPO mask reward and for inference-time pixel-AUROC
comparison against TruFor / FakeShield / SIDA.
"""
import numpy as np


def rasterize_soft_mask(boxes, confs, H, W, sigma_frac=0.15):
    """Boxes in [0,1000] coords; output mask in [0,1] of shape (H, W).

    Inside each box the value is conf * Gaussian falloff from the box center;
    outside the box it is 0. Multiple overlapping boxes are combined by max.
    """
    mask = np.zeros((H, W), dtype=np.float32)
    if not boxes:
        return mask
    if confs is None:
        confs = [1.0] * len(boxes)
    for (x0, y0, x1, y1), c in zip(boxes, confs):
        # Map [0,1000] -> pixel coords
        px0 = int(round(x0 / 1000 * W))
        py0 = int(round(y0 / 1000 * H))
        px1 = int(round(x1 / 1000 * W))
        py1 = int(round(y1 / 1000 * H))
        px0, px1 = sorted((max(0, px0), min(W, px1)))
        py0, py1 = sorted((max(0, py0), min(H, py1)))
        if px1 <= px0 or py1 <= py0:
            continue
        cx = (px0 + px1) / 2.0
        cy = (py0 + py1) / 2.0
        bw = px1 - px0
        bh = py1 - py0
        sigma = max(1.0, sigma_frac * min(bw, bh))
        ys = np.arange(py0, py1).reshape(-1, 1)
        xs = np.arange(px0, px1).reshape(1, -1)
        d2 = (xs - cx)**2 + (ys - cy)**2
        gauss = np.exp(-0.5 * d2 / (sigma**2)).astype(np.float32) * float(c)
        # Combine via max
        sub = mask[py0:py1, px0:px1]
        np.maximum(sub, gauss, out=sub)
    return mask


def rasterize_hard_mask(boxes, H, W):
    mask = np.zeros((H, W), dtype=np.uint8)
    for x0, y0, x1, y1 in boxes:
        px0 = int(round(x0 / 1000 * W))
        py0 = int(round(y0 / 1000 * H))
        px1 = int(round(x1 / 1000 * W))
        py1 = int(round(y1 / 1000 * H))
        px0, px1 = sorted((max(0, px0), min(W, px1)))
        py0, py1 = sorted((max(0, py0), min(H, py1)))
        if px1 > px0 and py1 > py0:
            mask[py0:py1, px0:px1] = 1
    return mask


def mask_iou(pred, gt, threshold=0.5):
    """IoU between binarized soft pred (>=threshold) and binary gt."""
    p = (pred >= threshold).astype(np.uint8)
    g = (gt >= 0.5).astype(np.uint8) if gt.dtype != np.uint8 else gt
    inter = int(((p == 1) & (g == 1)).sum())
    union = int(((p == 1) | (g == 1)).sum())
    if union == 0:
        return 1.0  # both empty -> perfect
    return inter / union


def reward_mask(pred_boxes, pred_confs, gt_boxes, H=128, W=128, threshold=0.5):
    """Mask IoU reward at fixed low resolution (cheap during RL rollouts)."""
    pred_mask = rasterize_soft_mask(pred_boxes, pred_confs, H, W)
    gt_mask = rasterize_hard_mask(gt_boxes, H, W)
    return mask_iou(pred_mask, gt_mask, threshold=threshold)


if __name__ == "__main__":
    pred = [[100, 100, 300, 300]]
    gt = [[120, 120, 280, 280]]
    print("mask reward", reward_mask(pred, [0.9], gt))
    print("empty/empty", reward_mask([], None, []))
    print("empty/gt", reward_mask([], None, [[100, 100, 200, 200]]))
