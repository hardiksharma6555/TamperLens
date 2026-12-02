"""OCR tool — offline-safe text-region detector.

Returns tokens in the schema enforced by ``bmvc_v4/tool_agent/registry.py``:

    {"tokens": [{"text": str, "bbox": [x0,y0,x1,y1], "conf": float}, ...]}

Coordinates are NORMALISED to [0, 1] (xyxy).

Loader priority (offline-safe):
    1. EasyOCR (if installed and a local model dir is reachable).
    2. PaddleOCR (if installed and local models exist).
    3. pytesseract (if the `tesseract` binary is on PATH).
    4. OpenCV MSER text-region proposals — pure heuristic, no text content.
       Returns conf=0.5 and text="".

The tool can be called either via the registry's async stub (which invokes
``run(image=..., region=...)`` in a worker thread) or directly through the
class API used by the agent scaffold builder.
"""

from __future__ import annotations

import os
import logging
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


log = logging.getLogger("bmvc_v4.tools.ocr")


# ---------------------------------------------------------------------------
# Backend probes (cached on import; never trigger network).
# ---------------------------------------------------------------------------
def _probe_easyocr() -> Optional[Any]:
    try:
        import easyocr  # type: ignore
        # Only use if a local model dir exists; otherwise easyocr will try to
        # download which fails offline.
        model_dir = os.path.expanduser("~/.EasyOCR/model")
        if not os.path.isdir(model_dir) or not os.listdir(model_dir):
            return None
        reader = easyocr.Reader(["en"],
                                gpu=False,
                                verbose=False,
                                model_storage_directory=model_dir,
                                download_enabled=False)
        return reader
    except Exception as e:  # pragma: no cover
        log.debug("easyocr unavailable: %s", e)
        return None


def _probe_pytesseract() -> Optional[Any]:
    try:
        import pytesseract  # type: ignore
        try:
            pytesseract.get_tesseract_version()
            return pytesseract
        except Exception:
            return None
    except Exception:
        return None


_EASY_READER = None
_TESS = None
_BACKEND_INIT = False


def _ensure_backends():
    global _EASY_READER, _TESS, _BACKEND_INIT
    if _BACKEND_INIT:
        return
    if os.environ.get("BMVC_OCR_FAST", "0") == "1":
        # Force MSER (no real OCR backends) for fast batch inference.
        _EASY_READER = None
        _TESS = None
    else:
        _EASY_READER = _probe_easyocr()
        _TESS = _probe_pytesseract()
    _BACKEND_INIT = True
    log.info("OCR backends: easyocr=%s tesseract=%s", bool(_EASY_READER),
             bool(_TESS))


# ---------------------------------------------------------------------------
# Backends
# ---------------------------------------------------------------------------
def _ocr_easyocr(image_bgr: np.ndarray) -> List[Dict[str, Any]]:
    import cv2
    H, W = image_bgr.shape[:2]
    out: List[Dict[str, Any]] = []
    # Downscale wide images so easyocr stays fast under CPU contention.
    max_side = int(os.environ.get("BMVC_OCR_MAX_SIDE", "800"))
    work = image_bgr
    if max(H, W) > max_side:
        scale = max_side / max(H, W)
        work = cv2.resize(image_bgr, (int(W * scale), int(H * scale)),
                          interpolation=cv2.INTER_AREA)
    try:
        results = _EASY_READER.readtext(work)  # type: ignore[union-attr]
    except Exception as e:
        log.warning("easyocr.readtext failed: %s", e)
        return []
    sH, sW = work.shape[:2]
    for poly, text, conf in results:
        xs = [p[0] for p in poly]
        ys = [p[1] for p in poly]
        x0, y0 = max(0.0, min(xs)), max(0.0, min(ys))
        x1, y1 = min(float(sW), max(xs)), min(float(sH), max(ys))
        if x1 <= x0 or y1 <= y0:
            continue
        # bboxes are in `work` coords; convert to normalised wrt original image.
        out.append({
            "text": str(text),
            "bbox": [x0 / sW, y0 / sH, x1 / sW, y1 / sH],
            "conf": float(conf),
        })
    return out


def _ocr_tesseract(image_bgr: np.ndarray) -> List[Dict[str, Any]]:
    import cv2
    H, W = image_bgr.shape[:2]
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    try:
        data = _TESS.image_to_data(
            rgb,  # type: ignore[union-attr]
            output_type=_TESS.Output.DICT)  # type: ignore[union-attr]
    except Exception as e:
        log.warning("tesseract image_to_data failed: %s", e)
        return []
    n = len(data.get("text", []))
    out: List[Dict[str, Any]] = []
    for i in range(n):
        text = (data["text"][i] or "").strip()
        try:
            conf = float(data["conf"][i])
        except Exception:
            conf = -1.0
        if not text or conf < 0:
            continue
        x, y, w, h = int(data["left"][i]), int(data["top"][i]), \
            int(data["width"][i]), int(data["height"][i])
        if w <= 1 or h <= 1:
            continue
        x0, y0, x1, y1 = x, y, x + w, y + h
        out.append({
            "text": text,
            "bbox": [x0 / W, y0 / H, x1 / W, y1 / H],
            "conf": conf / 100.0,
        })
    return out


def _ocr_mser(image_bgr: np.ndarray,
              max_regions: int = 60) -> List[Dict[str, Any]]:
    """OpenCV MSER text-region proposals. Fallback when no real OCR exists."""
    import cv2
    H, W = image_bgr.shape[:2]
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    try:
        mser = cv2.MSER_create()
        # Bias toward text-sized blobs.
        try:
            mser.setMinArea(60)
            mser.setMaxArea(int(0.05 * H * W))
        except Exception:
            pass
        regions, _ = mser.detectRegions(gray)
    except Exception as e:
        log.warning("MSER failed: %s", e)
        return []
    boxes: List[Tuple[int, int, int, int]] = []
    for pts in regions:
        x, y, w, h = cv2.boundingRect(pts.reshape(-1, 1, 2))
        if w < 8 or h < 6:
            continue
        ar = w / max(h, 1)
        if ar < 0.2 or ar > 20:
            continue
        boxes.append((x, y, x + w, y + h))
    # Crude NMS via greedy grouping.
    boxes.sort(key=lambda b: -(b[2] - b[0]) * (b[3] - b[1]))
    kept: List[Tuple[int, int, int, int]] = []
    for b in boxes:
        ok = True
        for k in kept:
            ix0, iy0 = max(b[0], k[0]), max(b[1], k[1])
            ix1, iy1 = min(b[2], k[2]), min(b[3], k[3])
            if ix1 > ix0 and iy1 > iy0:
                inter = (ix1 - ix0) * (iy1 - iy0)
                ba = (b[2] - b[0]) * (b[3] - b[1])
                if inter / max(ba, 1) > 0.5:
                    ok = False
                    break
        if ok:
            kept.append(b)
        if len(kept) >= max_regions:
            break
    out: List[Dict[str, Any]] = []
    for x0, y0, x1, y1 in kept:
        out.append({
            "text": "",
            "bbox": [x0 / W, y0 / H, x1 / W, y1 / H],
            "conf": 0.5,
        })
    return out


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
class OCR:
    """Stateless wrapper around the resolved OCR backend."""

    def __init__(self) -> None:
        _ensure_backends()
        if _EASY_READER is not None:
            self.backend = "easyocr"
        elif _TESS is not None:
            self.backend = "tesseract"
        else:
            self.backend = "mser"

    def detect(
            self,
            image_bgr: np.ndarray,
            region: Optional[Sequence[float]] = None) -> List[Dict[str, Any]]:
        H, W = image_bgr.shape[:2]
        crop = image_bgr
        ox, oy, scale_x, scale_y = 0.0, 0.0, 1.0, 1.0
        if region is not None and len(region) == 4:
            x0, y0, x1, y1 = region
            # Accept normalised [0,1] or pixel coords; auto-detect.
            if max(x0, y0, x1, y1) <= 1.5:
                px0, py0 = int(round(x0 * W)), int(round(y0 * H))
                px1, py1 = int(round(x1 * W)), int(round(y1 * H))
            else:
                px0, py0, px1, py1 = int(x0), int(y0), int(x1), int(y1)
            px0, py0 = max(0, px0), max(0, py0)
            px1, py1 = min(W, px1), min(H, py1)
            if px1 > px0 and py1 > py0:
                crop = image_bgr[py0:py1, px0:px1]
                ox, oy = px0 / W, py0 / H
                scale_x = (px1 - px0) / W
                scale_y = (py1 - py0) / H
        if self.backend == "easyocr":
            toks = _ocr_easyocr(crop)
        elif self.backend == "tesseract":
            toks = _ocr_tesseract(crop)
        else:
            toks = _ocr_mser(crop)
        # Map crop-normalised bboxes back to full-image normalised coords.
        if region is not None and (ox or oy or scale_x != 1.0
                                   or scale_y != 1.0):
            for t in toks:
                x0, y0, x1, y1 = t["bbox"]
                t["bbox"] = [
                    ox + x0 * scale_x,
                    oy + y0 * scale_y,
                    ox + x1 * scale_x,
                    oy + y1 * scale_y,
                ]
        return toks


# ---------------------------------------------------------------------------
# Registry entry point
# ---------------------------------------------------------------------------
_OCR_SINGLETON: Optional[OCR] = None


def _get_ocr() -> OCR:
    global _OCR_SINGLETON
    if _OCR_SINGLETON is None:
        _OCR_SINGLETON = OCR()
    return _OCR_SINGLETON


def run(image: str,
        region: Optional[Sequence[float]] = None) -> Dict[str, Any]:
    """Registry entry — read image from disk, return tokens dict."""
    import cv2
    img = cv2.imread(str(image))
    if img is None:
        return {"tokens": []}
    try:
        tokens = _get_ocr().detect(img, region=region)
    except Exception as e:  # pragma: no cover
        log.warning("ocr.run failed: %s", e)
        return {"tokens": []}
    # Guard against schema violation.
    safe: List[Dict[str, Any]] = []
    for t in tokens:
        bb = t.get("bbox") or [0.0, 0.0, 0.0, 0.0]
        safe.append({
            "text":
            str(t.get("text", "")),
            "bbox": [float(bb[0]),
                     float(bb[1]),
                     float(bb[2]),
                     float(bb[3])],
            "conf":
            float(t.get("conf", 0.0)),
        })
    return {"tokens": safe}


__all__ = ["OCR", "run"]
