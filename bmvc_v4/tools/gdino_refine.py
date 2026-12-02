"""GroundingDINO refinement wrapper.

Given a coarse bbox proposed by the Qwen3-VL grounding head, tighten it by
running an open-vocabulary detector inside a dilated crop around the proposal.
Designed for FID/FantasyID field localization (face photo, name text, dob, ...).

Usage:
    refiner = GroundingDINORefiner()  # auto offline, base by default
    out = refiner.refine(image_bgr, [x1, y1, x2, y2], "face photo")
    # -> {"bbox": [x1, y1, x2, y2], "score": float, "refined": bool}
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Sequence

import numpy as np


import torch  # noqa: E402
from PIL import Image  # noqa: E402

_LOCAL_CANDIDATES = (
    "IDEA-Research/grounding-dino-base",
    "IDEA-Research/grounding-dino-tiny",
)

BBox = Sequence[float]  # [x1, y1, x2, y2] in full-image pixels


def _iou(a: BBox, b: BBox) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def _dilate_bbox(bbox: BBox, W: int, H: int, scale: float = 1.5) -> List[int]:
    x1, y1, x2, y2 = bbox
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    w, h = (x2 - x1) * scale, (y2 - y1) * scale
    nx1 = int(max(0, round(cx - w / 2.0)))
    ny1 = int(max(0, round(cy - h / 2.0)))
    nx2 = int(min(W, round(cx + w / 2.0)))
    ny2 = int(min(H, round(cy + h / 2.0)))
    if nx2 <= nx1:
        nx2 = min(W, nx1 + 1)
    if ny2 <= ny1:
        ny2 = min(H, ny1 + 1)
    return [nx1, ny1, nx2, ny2]


class GroundingDINORefiner:
    """Tighten coarse VLM-proposed bboxes using GroundingDINO inside a dilated crop."""

    def __init__(
        self,
        model_id: Optional[str] = None,
        device: Optional[str] = None,
        box_threshold: float = 0.3,
        text_threshold: float = 0.25,
        dilate_scale: float = 1.5,
        min_keep_iou: float = 0.3,
        dtype: Optional[torch.dtype] = None,
    ):
        self.box_threshold = box_threshold
        self.text_threshold = text_threshold
        self.dilate_scale = dilate_scale
        # Reject refinements whose IoU with the coarse proposal drops below this:
        # GroundingDINO sometimes latches onto a sub-region (e.g. inner face vs.
        # the photo frame). Keeping the coarse box is safer than shrinking too far.
        self.min_keep_iou = min_keep_iou
        self.device = device or ("cuda"
                                 if torch.cuda.is_available() else "cpu")
        self.dtype = dtype or (torch.float16
                               if "cuda" in self.device else torch.float32)

        self.processor, self.model, self.model_id = self._load(model_id)
        self.model.to(self.device).eval()

    # ------------------------------------------------------------------ loader
    def _load(self, model_id: Optional[str]):
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        candidates = [model_id] if model_id else list(_LOCAL_CANDIDATES)
        last_err: Optional[Exception] = None
        for mid in candidates:
            if mid is None:
                continue
            try:
                proc = AutoProcessor.from_pretrained(mid,
                                                     local_files_only=True)
                mdl = AutoModelForZeroShotObjectDetection.from_pretrained(
                    mid, local_files_only=True, torch_dtype=self.dtype)
                return proc, mdl, mid
            except Exception as e:  # noqa: BLE001
                last_err = e
                continue

        # Fall back to torch.hub IDEA-Research repo if HF cache is missing.
        try:
            import torch.hub as hub  # noqa: F401

            raise RuntimeError(
                "No local HF GroundingDINO checkpoint found and torch.hub fallback "
                "is not wired in this environment. Pre-download "
                "IDEA-Research/grounding-dino-base or -tiny to HF_HOME.")
        except Exception as e:  # noqa: BLE001
            raise RuntimeError(
                f"Failed to load GroundingDINO: {last_err or e}. "
                "Try `pip install 'transformers[grounding_dino]'` and ensure the "
                "model is present in the local HF cache.") from (last_err or e)

    # ----------------------------------------------------------------- helpers
    @staticmethod
    def _format_prompt(text_prompt: str) -> str:
        # GroundingDINO expects lowercase, period-terminated phrases.
        t = text_prompt.strip().lower()
        if not t.endswith("."):
            t = t + "."
        return t

    @torch.inference_mode()
    def _detect(self, pil_crop: Image.Image, text_prompt: str):
        prompt = self._format_prompt(text_prompt)
        inputs = self.processor(images=pil_crop,
                                text=prompt,
                                return_tensors="pt").to(self.device)
        # cast pixel_values to model dtype on GPU
        if "pixel_values" in inputs and inputs[
                "pixel_values"].dtype != self.dtype:
            inputs["pixel_values"] = inputs["pixel_values"].to(self.dtype)
        outputs = self.model(**inputs)
        target_size = torch.tensor([pil_crop.size[::-1]],
                                   device=self.device)  # (H, W)
        post = self.processor.post_process_grounded_object_detection(
            outputs,
            inputs["input_ids"],
            threshold=self.box_threshold,
            text_threshold=self.text_threshold,
            target_sizes=target_size,
        )[0]
        return post  # dict with 'scores','boxes','labels'

    # -------------------------------------------------------------------- API
    def refine(
        self,
        image_bgr: np.ndarray,
        coarse_bbox: BBox,
        text_prompt: str,
    ) -> Dict:
        """Return tightened bbox in full-image coords."""
        if image_bgr is None or image_bgr.size == 0:
            return {
                "bbox": list(map(float, coarse_bbox)),
                "score": 0.0,
                "refined": False
            }

        H, W = image_bgr.shape[:2]
        cx1, cy1, cx2, cy2 = [float(v) for v in coarse_bbox]
        # Clamp & sanity
        cx1, cx2 = max(0.0, cx1), min(float(W), cx2)
        cy1, cy2 = max(0.0, cy1), min(float(H), cy2)
        if cx2 <= cx1 or cy2 <= cy1:
            return {
                "bbox": list(map(float, coarse_bbox)),
                "score": 0.0,
                "refined": False
            }

        crop_box = _dilate_bbox([cx1, cy1, cx2, cy2], W, H, self.dilate_scale)
        cx, cy, cX, cY = crop_box
        crop_bgr = image_bgr[cy:cY, cx:cX]
        if crop_bgr.size == 0:
            return {
                "bbox": [cx1, cy1, cx2, cy2],
                "score": 0.0,
                "refined": False
            }

        # BGR -> RGB -> PIL
        crop_rgb = crop_bgr[:, :, ::-1]
        pil_crop = Image.fromarray(np.ascontiguousarray(crop_rgb))

        try:
            post = self._detect(pil_crop, text_prompt)
        except Exception:
            return {
                "bbox": [cx1, cy1, cx2, cy2],
                "score": 0.0,
                "refined": False
            }

        scores = post.get("scores")
        boxes = post.get("boxes")
        if scores is None or boxes is None or len(scores) == 0:
            return {
                "bbox": [cx1, cy1, cx2, cy2],
                "score": 0.0,
                "refined": False
            }

        scores_t = scores.detach().float().cpu()
        boxes_t = boxes.detach().float().cpu()

        # pick best detection that overlaps the (crop-local) coarse bbox most;
        # fall back to highest score if none overlap.
        local_coarse = [cx1 - cx, cy1 - cy, cx2 - cx, cy2 - cy]
        best_idx, best_metric = -1, -1.0
        for i, (s, b) in enumerate(zip(scores_t.tolist(), boxes_t.tolist())):
            if s < self.box_threshold:
                continue
            iou = _iou(local_coarse, b)
            metric = 0.5 * iou + 0.5 * s  # balance overlap with confidence
            if metric > best_metric:
                best_metric, best_idx = metric, i

        if best_idx < 0:
            return {
                "bbox": [cx1, cy1, cx2, cy2],
                "score": 0.0,
                "refined": False
            }

        # Guard: if the best detection drifted too far from the coarse proposal,
        # GroundingDINO probably anchored on a sub-part (e.g. inner face vs. the
        # printed photo cell). Keeping the coarse box is safer than shrinking.
        best_local_iou = _iou(local_coarse, boxes_t[best_idx].tolist())
        if best_local_iou < self.min_keep_iou:
            return {
                "bbox": [cx1, cy1, cx2, cy2],
                "score": float(scores_t[best_idx].item()),
                "refined": False,
            }

        bx1, by1, bx2, by2 = boxes_t[best_idx].tolist()
        # map back to full-image coords
        gx1 = float(bx1 + cx)
        gy1 = float(by1 + cy)
        gx2 = float(bx2 + cx)
        gy2 = float(by2 + cy)
        # clamp
        gx1, gx2 = max(0.0, gx1), min(float(W), gx2)
        gy1, gy2 = max(0.0, gy1), min(float(H), gy2)
        if gx2 <= gx1 or gy2 <= gy1:
            return {
                "bbox": [cx1, cy1, cx2, cy2],
                "score": 0.0,
                "refined": False
            }

        return {
            "bbox": [gx1, gy1, gx2, gy2],
            "score": float(scores_t[best_idx].item()),
            "refined": True,
        }

    def refine_batch(
        self,
        image_bgr: np.ndarray,
        regions: List[Dict],
    ) -> List[Dict]:
        """regions: [{'bbox': [..], 'text_prompt': str, ...}] -> same dicts with refined bbox/score."""
        out = []
        for r in regions:
            res = self.refine(image_bgr, r["bbox"], r["text_prompt"])
            new = dict(r)
            new["bbox"] = res["bbox"]
            new["refine_score"] = res["score"]
            new["refined"] = res["refined"]
            out.append(new)
        return out


# Convenience: phrase mapping for FID field types -> grounding prompts.
FID_PROMPTS = {
    # For ID cards the GT "face" box is the printed photo cell, not the inner
    # face. Phrase it as a portrait photograph so GroundingDINO picks the cell
    # rather than the tighter face crop.
    "face": "portrait photograph on id card",
    "face_photo": "portrait photograph on id card",
    "portrait": "portrait photograph on id card",
    "name": "name text",
    "surname": "surname text",
    "dob": "date of birth digits",
    "date": "date text",
    "year": "year digits",
    "signature": "handwritten signature",
    "mrz": "machine readable zone text",
    "doc_no": "document number digits",
    "id_number": "id number digits",
    "logo": "logo emblem",
}


def field_to_prompt(field_name: str) -> str:
    raw = (field_name or "").strip()
    key = raw.lower()
    if key in FID_PROMPTS:
        return FID_PROMPTS[key]

    # Common short FID codes seen in FantasyID JSON.
    SHORT = {
        "doi": "issue date text",
        "doe": "expiry date text",
        "dob": "date of birth digits",
        "exp": "expiry date text",
        "iss": "issue date text",
        "nat": "nationality text",
        "sex": "sex text",
    }
    if key in SHORT:
        return SHORT[key]

    # Arabic field labels in FantasyID -> semantic English prompts.
    # (Latin-script GroundingDINO has weak prior on raw Arabic strings, so we
    # translate the common label types and fall back to a generic text prompt.)
    AR_MAP = [
        ("الاسم", "name text"),
        ("الإسم", "name text"),
        ("اسم", "name text"),
        ("الميلاد", "date of birth digits"),
        ("تاريخ الميلاد", "date of birth digits"),
        ("الإصدار", "issue date text"),
        ("صالح لغاية", "expiry date text"),
        ("انتهاء", "expiry date text"),
        ("الجنسية", "nationality text"),
        ("الجنس", "sex text"),
        ("الرقم", "document number digits"),
    ]
    for ar, prompt in AR_MAP:
        if ar in raw:
            return prompt

    # Heuristic fall-throughs on English keys.
    if "date" in key or "expir" in key or "issue" in key:
        return "date text"
    if "name" in key:
        return "name text"
    if "photo" in key or "face" in key:
        return "portrait photograph on id card"
    if "number" in key or key.endswith("no") or key == "no":
        return "document number digits"
    return f"{key} text" if key else "text region"


__all__ = ["GroundingDINORefiner", "field_to_prompt", "FID_PROMPTS"]
