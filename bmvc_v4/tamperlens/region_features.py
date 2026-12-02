"""Per-region forensic features computed from the input image.

This module is the single place where the evidence-pack features are
computed. Every function takes image pixels (and region boxes) as input.

Features (per region):
  ELA       mean error-level-analysis energy (JPEG q=90, scale 15)
  SRM       mean absolute response of three SRM high-pass kernels
  Noise     Laplacian median-absolute-deviation noise estimate
  Contrast  |region mean - image mean| / image mean (grayscale)
  Freq      high-frequency / low-frequency Fourier energy ratio
  Colour    KL divergence of the region HSV histogram vs. the full image

Image level: ELA mean/std, SRM mean and CRNV (std of region noise levels).

`image_evidence()` returns a dict with the same schema as the evidence
records produced by generate_ostf_evidence.py / generate_fantasyid_evidence.py
(keys `regions`, `image_ela_mean`, `image_ela_std`, `image_srm_mean`,
`n_regions`), so the prompt builders in eval_joint_cot.py work unchanged.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import cv2
import numpy as np
from scipy.ndimage import convolve

# --------------------------------------------------------------------------- #
# Image-level maps
# --------------------------------------------------------------------------- #
_SRM_KERNELS = [
    np.array([[-1, 2, -1], [2, -4, 2], [-1, 2, -1]], dtype=np.float32),
    np.array([[0, 0, 0, 0, 0], [0, -1, 2, -1, 0], [0, 2, -4, 2, 0],
              [0, -1, 2, -1, 0], [0, 0, 0, 0, 0]],
             dtype=np.float32),
    np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32),
]


def compute_ela(image: np.ndarray,
                quality: int = 90,
                scale: float = 15.0) -> np.ndarray:
    """ELA map, float32 (H, W) in [0, 1]."""
    _, enc = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    recompressed = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    diff = cv2.absdiff(image, recompressed).astype(np.float32)
    return np.clip(diff.mean(axis=2) * scale / 255.0, 0.0, 1.0)


def compute_srm(gray: np.ndarray) -> np.ndarray:
    """SRM high-pass responses, float32 (3, H, W)."""
    g = gray.astype(np.float32)
    return np.stack([convolve(g, k, mode="reflect") for k in _SRM_KERNELS],
                    axis=0)


# --------------------------------------------------------------------------- #
# Region helpers
# --------------------------------------------------------------------------- #
def _clip_box(bbox: Sequence[float], w: int, h: int):
    x1, y1, x2, y2 = (int(v) for v in bbox[:4])
    x1 = max(0, min(w - 1, x1))
    y1 = max(0, min(h - 1, y1))
    x2 = max(x1 + 1, min(w, x2))
    y2 = max(y1 + 1, min(h, y2))
    return x1, y1, x2, y2


def region_ela_energy(ela_map: np.ndarray, bbox: Sequence[float]) -> float:
    h, w = ela_map.shape
    x1, y1, x2, y2 = _clip_box(bbox, w, h)
    region = ela_map[y1:y2, x1:x2]
    return float(np.mean(region)) if region.size else 0.0


def region_srm_energy(srm_map: np.ndarray, bbox: Sequence[float]) -> float:
    _, h, w = srm_map.shape
    x1, y1, x2, y2 = _clip_box(bbox, w, h)
    region = srm_map[:, y1:y2, x1:x2]
    return float(np.mean(np.abs(region))) if region.size else 0.0


def region_contrast(image: np.ndarray, bbox: Sequence[float]) -> float:
    h, w = image.shape[:2]
    x1, y1, x2, y2 = _clip_box(bbox, w, h)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    image_mean = float(np.mean(gray))
    if image_mean < 1e-6:
        return 0.0
    region_mean = float(np.mean(gray[y1:y2, x1:x2]))
    return abs(region_mean - image_mean) / (image_mean + 1e-6)


def noise_level(patch_bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2GRAY).astype(np.float64)
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    return float(np.median(np.abs(lap)) * 1.4826)


def freq_ratio(patch_bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    mag = np.abs(np.fft.fftshift(np.fft.fft2(gray)))
    h, w = mag.shape
    cy, cx = h // 2, w // 2
    r_low = max(1, min(h, w) // 8)
    r_high = max(1, min(h, w) // 3)
    y, x = np.ogrid[:h, :w]
    d2 = (y - cy)**2 + (x - cx)**2
    low = np.sum(mag[d2 <= r_low**2]**2) + 1e-10
    high = np.sum(mag[d2 >= r_high**2]**2) + 1e-10
    return float(high / low)


def color_divergence(patch_bgr: np.ndarray, image_bgr: np.ndarray) -> float:

    def hist_norm(img, bins=32):
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        hh = cv2.calcHist([hsv], [0, 1], None, [bins, bins],
                          [0, 180, 0, 256]).flatten() + 1e-10
        return hh / hh.sum()

    p = hist_norm(patch_bgr)
    q = hist_norm(image_bgr)
    return float(np.sum(p * np.log(p / q)))


class ImageMaps:
    """Caches the ELA / SRM maps of one image so many regions can be scored."""

    def __init__(self, image_bgr: np.ndarray):
        self.image = image_bgr
        self.H, self.W = image_bgr.shape[:2]
        self.ela = compute_ela(image_bgr)
        self.srm = compute_srm(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY))

    def region_features(self, bbox_xyxy: Sequence[float]) -> Dict[str, float]:
        x1, y1, x2, y2 = _clip_box(bbox_xyxy, self.W, self.H)
        patch = self.image[y1:y2, x1:x2]
        if patch.shape[0] < 2 or patch.shape[1] < 2:
            patch = self.image[max(0, y1 - 1):y1 + 2, max(0, x1 - 1):x1 + 2]
        return {
            "ELA": region_ela_energy(self.ela, (x1, y1, x2, y2)),
            "SRM": region_srm_energy(self.srm, (x1, y1, x2, y2)),
            "Noise": noise_level(patch),
            "Contrast": region_contrast(self.image, (x1, y1, x2, y2)),
            "Freq": freq_ratio(patch),
            "Colour": color_divergence(patch, self.image),
        }

    def image_level(self) -> Dict[str, float]:
        return {
            "image_ela_mean": float(np.mean(self.ela)),
            "image_ela_std": float(np.std(self.ela)),
            "image_srm_mean": float(np.mean(np.abs(self.srm))),
        }


# --------------------------------------------------------------------------- #
# Text-region detection from pixels (fallback when no OCR engine is present)
# --------------------------------------------------------------------------- #
def detect_text_lines_cv(image_bgr: np.ndarray,
                         max_lines: int = 60) -> List[List[int]]:
    """Morphological text-line detector. Returns pixel xyxy boxes.

    Gradient -> Otsu -> horizontal closing -> connected components, filtered by
    size and aspect ratio. Needs only OpenCV, so it is the offline fallback for
    the OCR-based proposer.
    """
    H, W = image_bgr.shape[:2]
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    scale = 1.0
    if max(H, W) > 1600:
        scale = 1600.0 / max(H, W)
        gray = cv2.resize(gray, (int(W * scale), int(H * scale)))
    grad = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    _, bw = cv2.threshold(grad, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    kw = max(9, gray.shape[1] // 60)
    closed = cv2.morphologyEx(
        bw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (kw, 1)))
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    gh, gw = gray.shape[:2]
    boxes = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if h < 6 or w < 12 or h > 0.25 * gh or w > 0.95 * gw:
            continue
        if w / float(h) < 1.2:
            continue
        fill = cv2.countNonZero(bw[y:y + h, x:x + w]) / float(w * h)
        if fill < 0.15:
            continue
        boxes.append([
            int(x / scale),
            int(y / scale),
            int((x + w) / scale),
            int((y + h) / scale)
        ])
    boxes.sort(key=lambda b: (b[1], b[0]))
    return boxes[:max_lines]


# --------------------------------------------------------------------------- #
# Evidence record for the headline-model prompt (eval_joint_cot.py)
# --------------------------------------------------------------------------- #
def image_evidence(image_path: str,
                   proposer: str = "auto",
                   max_regions: int = 60) -> Optional[Dict[str, Any]]:
    """Compute the evidence record of one image from its pixels only.

    Regions come from the text-line proposer in
    FantasyID/localization/m1_proposer.py (EasyOCR when available, otherwise
    the OpenCV fallback above), in reading order, which matches the order
    used by generate_*_evidence.py. Returns None if the image cannot be read.
    """
    from FantasyID.localization import m1_proposer

    image = cv2.imread(image_path)
    if image is None:
        return None
    maps = ImageMaps(image)
    prop = m1_proposer.propose_from_array(image, text_backend=proposer)
    regions = []
    for line in prop["text_lines"][:max_regions]:
        x, y, w, h = line["bbox"]
        bb = [x, y, x + w, y + h]
        f = maps.region_features(bb)
        regions.append({
            "bbox": [round(float(v), 1) for v in bb],
            "field_name": line.get("slot_type", "text_value"),
            "text": line.get("text", ""),
            "ela_energy": round(f["ELA"], 4),
            "srm_energy": round(f["SRM"], 4),
            "contrast": round(f["Contrast"], 4),
            "noise_level": round(f["Noise"], 4),
            "freq_ratio": round(f["Freq"], 4),
            "color_div": round(f["Colour"], 4),
        })
    ocr_text = " ".join(r["text"] for r in regions if r["text"])
    out = {k: round(v, 4) for k, v in maps.image_level().items()}
    noise = [r["noise_level"] for r in regions]
    out.update({
        "regions": regions,
        "n_regions": len(regions),
        "crnv": round(float(np.std(noise)), 4) if noise else 0.0,
        "ocr_text": ocr_text,
        "h": maps.H,
        "w": maps.W,
        "proposer_meta": prop.get("meta", {}),
    })
    return out
