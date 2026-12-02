"""ForensicCoT-v2 reward stack for GRPO Stage 2."""
from .parser import parse_response
from .giou import iou, giou, hungarian_giou
from .mask import rasterize_soft_mask, rasterize_hard_mask, mask_iou, reward_mask
from .composite import composite_reward

__all__ = [
    "parse_response",
    "iou",
    "giou",
    "hungarian_giou",
    "rasterize_soft_mask",
    "rasterize_hard_mask",
    "mask_iou",
    "reward_mask",
    "composite_reward",
]
