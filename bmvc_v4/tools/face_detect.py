"""Face detection tool — offline-safe via OpenCV Haar cascade.

Returns faces in the schema enforced by ``bmvc_v4/tool_agent/registry.py``:

    {"faces": [{"bbox": [x0,y0,x1,y1], "conf": float}, ...]}

Coordinates are NORMALISED to [0, 1] (xyxy). Confidence is the inverse of
the multi-scale neighbour count, normalised to [0, 1].
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional

import numpy as np

log = logging.getLogger("bmvc_v4.tools.face_detect")


class FaceDetect:
    """Stateless wrapper around the OpenCV Haar frontal-face cascade."""

    def __init__(self,
                 cascade_path: Optional[str] = None,
                 scale_factor: float = 1.15,
                 min_neighbors: int = 4,
                 min_size: int = 32) -> None:
        import cv2
        if cascade_path is None:
            cascade_path = os.path.join(cv2.data.haarcascades,
                                        "haarcascade_frontalface_default.xml")
        self.cascade_path = cascade_path
        self.scale_factor = float(scale_factor)
        self.min_neighbors = int(min_neighbors)
        self.min_size = int(min_size)
        self._cascade = cv2.CascadeClassifier(cascade_path)
        if self._cascade.empty():
            raise RuntimeError(
                f"face cascade did not load from {cascade_path}")

    def detect(self, image_bgr: np.ndarray) -> List[Dict[str, Any]]:
        import cv2
        if image_bgr is None or image_bgr.size == 0:
            return []
        H, W = image_bgr.shape[:2]
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        try:
            rects, _rejects, weights = self._cascade.detectMultiScale3(
                gray,
                scaleFactor=self.scale_factor,
                minNeighbors=self.min_neighbors,
                minSize=(self.min_size, self.min_size),
                outputRejectLevels=True,
            )
        except Exception as e:
            log.warning("haar detectMultiScale3 failed (%s); falling back", e)
            rects = self._cascade.detectMultiScale(
                gray,
                scaleFactor=self.scale_factor,
                minNeighbors=self.min_neighbors,
                minSize=(self.min_size, self.min_size),
            )
            weights = np.array([0.5] * len(rects), dtype=np.float32)
        out: List[Dict[str, Any]] = []
        if rects is None or len(rects) == 0:
            return out
        for (x, y, w, h), wt in zip(rects, np.asarray(weights).reshape(-1)):
            x0, y0 = max(0, int(x)), max(0, int(y))
            x1, y1 = min(W, int(x + w)), min(H, int(y + h))
            if x1 <= x0 or y1 <= y0:
                continue
            # Normalise rough weight (haar weights ~ 0..10) to [0,1].
            conf = float(min(1.0, max(0.0, wt / 10.0)))
            if conf == 0.0:
                conf = 0.5
            out.append({
                "bbox": [x0 / W, y0 / H, x1 / W, y1 / H],
                "conf": conf,
            })
        # Sort by area descending (largest face first).
        out.sort(key=lambda d: -((d["bbox"][2] - d["bbox"][0]) *
                                 (d["bbox"][3] - d["bbox"][1])))
        return out


_FACE_SINGLETON: Optional[FaceDetect] = None


def _get_face() -> FaceDetect:
    global _FACE_SINGLETON
    if _FACE_SINGLETON is None:
        _FACE_SINGLETON = FaceDetect()
    return _FACE_SINGLETON


def run(image: str) -> Dict[str, Any]:
    """Registry entry — read image from disk, return faces dict."""
    import cv2
    img = cv2.imread(str(image))
    if img is None:
        return {"faces": []}
    try:
        faces = _get_face().detect(img)
    except Exception as e:  # pragma: no cover
        log.warning("face_detect.run failed: %s", e)
        return {"faces": []}
    safe: List[Dict[str, Any]] = []
    for f in faces:
        bb = f.get("bbox") or [0.0, 0.0, 0.0, 0.0]
        safe.append({
            "bbox": [float(bb[0]),
                     float(bb[1]),
                     float(bb[2]),
                     float(bb[3])],
            "conf":
            float(f.get("conf", 0.5)),
        })
    return {"faces": safe}


__all__ = ["FaceDetect", "run"]
