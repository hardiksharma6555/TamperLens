"""DINOv3 suspicion-ranking tool — wraps ``dinov3_rank.DINOv3Ranker``.

Returns ranked regions in the schema enforced by ``bmvc_v4/tool_agent/registry.py``:

    {"ranked": [{"bbox": [x0,y0,x1,y1], "score": float}, ...]}

If a DINOv3/DINOv2 checkpoint is not reachable (offline + no cache), the
tool gracefully returns ``{"ranked": []}`` so the calling pipeline never
crashes.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

log = logging.getLogger("bmvc_v4.tools.dinov3_suspicion_rank")

_RANKER = None
_RANKER_TRIED = False


def _try_get_ranker():
    global _RANKER, _RANKER_TRIED
    if _RANKER_TRIED:
        return _RANKER
    _RANKER_TRIED = True
    try:
        from bmvc_v4.tools.dinov3_rank import DINOv3Ranker
        _RANKER = DINOv3Ranker()
        log.info("dinov3 ranker loaded (backend=%s)", _RANKER.backend)
    except Exception as e:
        log.warning("dinov3 ranker unavailable; returning empty ranking (%s)",
                    e)
        _RANKER = None
    return _RANKER


def _bbox_to_pixel(bb: Sequence[float], H: int, W: int) -> List[int]:
    x0, y0, x1, y1 = [float(v) for v in bb[:4]]
    if max(x0, y0, x1, y1) <= 1.5:
        return [
            int(round(x0 * W)),
            int(round(y0 * H)),
            int(round(x1 * W)),
            int(round(y1 * H))
        ]
    return [int(x0), int(y0), int(x1), int(y1)]


def run(image: str,
        regions: Optional[Sequence[Sequence[float]]] = None) -> Dict[str, Any]:
    """Registry entry — rank candidate regions by DINOv3 patch anomaly.

    ``regions`` may be either a list of pixel xyxy boxes (any coord >1.5) or
    normalised [0,1] xyxy boxes. Output bboxes are returned in normalised
    [0,1] xyxy for consistency with the v4 tool family.
    """
    import cv2
    img = cv2.imread(str(image))
    if img is None or regions is None or len(regions) == 0:
        return {"ranked": []}
    H, W = img.shape[:2]
    ranker = _try_get_ranker()
    if ranker is None:
        return {"ranked": []}
    pix_regions = []
    norm_regions = []
    for bb in regions:
        if bb is None or len(bb) < 4:
            continue
        px = _bbox_to_pixel(bb, H, W)
        if px[2] <= px[0] or px[3] <= px[1]:
            continue
        pix_regions.append({"bbox": px})
        norm_regions.append([px[0] / W, px[1] / H, px[2] / W, px[3] / H])
    if not pix_regions:
        return {"ranked": []}
    try:
        scored = ranker.rank(img, pix_regions)
    except Exception as e:  # pragma: no cover
        log.warning("dinov3 rank failed: %s", e)
        return {"ranked": []}
    out: List[Dict[str, Any]] = []
    for r in scored:
        bb_px = r["bbox"]
        out.append({
            "bbox": [
                float(bb_px[0] / W),
                float(bb_px[1] / H),
                float(bb_px[2] / W),
                float(bb_px[3] / H),
            ],
            "score":
            float(r.get("suspicion", 0.0)),
        })
    return {"ranked": out}


__all__ = ["run"]
