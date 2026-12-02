"""Face identity tool — InsightFace ArcFace embedding-mismatch scoring.

For FantasyID-style ID-document forensics we need a per-face identity signal:
face-swap attacks ("facedancer") replace the main portrait but leave the
secondary headshot intact, so an identity-mismatch z-score between faces in
the SAME image is highly diagnostic.

This module wraps the InsightFace ``buffalo_s`` pack and exposes a single
high-level helper ``compute_face_identity_score`` plus a registry-style
``run`` function returning the schema documented in the spec:

    {"face_identity": [
        {"bbox": [x0,y0,x1,y1],            # NORMALISED [0,1] xyxy
         "identity_mismatch_z": float,     # how unlike the rest this face is
         "self_similarity": float,         # mean cosine sim to other faces
         "neighbour_count": int},
        ...
    ]}

If InsightFace fails to import or to load offline, the module logs a warning
and returns ``{"face_identity": []}`` so callers can gracefully fall back to
SRM/noise-only features.
"""

from __future__ import annotations

import logging
import os
import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

log = logging.getLogger("bmvc_v4.tools.face_identity")

_DEFAULT_PACK = os.environ.get("BMVC_INSIGHTFACE_PACK", "buffalo_s")
_DEFAULT_ROOT = os.environ.get("BMVC_INSIGHTFACE_ROOT",
                               os.path.expanduser("~/.insightface"))

# Module-level lazy singleton + lock for thread-safety inside one process.
_APP_LOCK = threading.Lock()
_APP: Optional[Any] = None
_APP_BROKEN = False


def _try_load_app() -> Optional[Any]:
    """Lazily build the InsightFace FaceAnalysis app (CPU provider).

    Returns None on any failure and sets ``_APP_BROKEN`` so future calls are
    no-ops.
    """
    global _APP, _APP_BROKEN
    if _APP is not None:
        return _APP
    if _APP_BROKEN:
        return None
    with _APP_LOCK:
        if _APP is not None:
            return _APP
        if _APP_BROKEN:
            return None
        try:
            from insightface.app import FaceAnalysis
        except Exception as e:
            log.warning("insightface import failed: %s", e)
            _APP_BROKEN = True
            return None
        try:
            # CPU provider: ArcFace embeddings are cheap (~30ms/face) and we
            # don't want to compete with the VLM for the GPU.
            app = FaceAnalysis(
                name=_DEFAULT_PACK,
                root=_DEFAULT_ROOT,
                providers=["CPUExecutionProvider"],
                allowed_modules=["detection", "recognition"],
            )
            app.prepare(ctx_id=-1, det_size=(640, 640))
        except Exception as e:
            log.warning("insightface app load failed: %s", e)
            _APP_BROKEN = True
            return None
        _APP = app
        log.info("insightface ready (pack=%s, providers=CPU)", _DEFAULT_PACK)
        return _APP


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    na = np.linalg.norm(a) + 1e-9
    nb = np.linalg.norm(b) + 1e-9
    return float(np.dot(a, b) / (na * nb))


def _bbox_iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix0 = max(a[0], b[0])
    iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2])
    iy1 = min(a[3], b[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    bb = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(aa + bb - inter, 1e-9)


def detect_all_faces(image_bgr: np.ndarray) -> List[Dict[str, Any]]:
    """Run InsightFace once on the whole image, return [{bbox_px, embedding,
    det_score}, ...].

    Returns [] if the InsightFace app is unavailable or detection finds no
    faces.
    """
    app = _try_load_app()
    if app is None or image_bgr is None or image_bgr.size == 0:
        return []
    try:
        faces = app.get(image_bgr)
    except Exception as e:
        log.warning("insightface.get failed: %s", e)
        return []
    out: List[Dict[str, Any]] = []
    for f in faces:
        bbox = [float(v) for v in f.bbox.tolist()]
        emb = getattr(f, "embedding", None)
        if emb is None:
            continue
        out.append({
            "bbox_px": bbox,
            "embedding": np.asarray(emb, dtype=np.float32),
            "det_score": float(getattr(f, "det_score", 0.0)),
        })
    return out


def _identity_stats(
    target_emb: np.ndarray,
    others: List[np.ndarray],
) -> Tuple[float, float, int]:
    """Return (identity_mismatch_z, self_similarity, neighbour_count).

    ``self_similarity`` = mean cosine similarity of ``target`` to all other
    faces in the same image.

    Empirically on FantasyID (calibration on 30 samples per class):
      - pristine ID-document images have a main portrait + a small secondary
        headshot of a DIFFERENT person; mean self-sim ~ 0.67 (std 0.10).
      - facedancer face-swap attack images push the two faces toward the same
        synthetic identity; mean self-sim ~ 0.84 (std 0.04).
    So high self-sim => suspected face-swap. We define z such that POSITIVE
    z means "suspicious" by centring on the pristine mean (0.67) and scaling
    by the pooled std (0.08):  z = (self_sim - 0.67) / 0.08
    A pristine face gives z ~ 0; a face-swap gives z ~ +2.
    """
    if not others:
        return 0.0, 1.0, 0
    sims = [_cos(target_emb, o) for o in others]
    self_sim = float(np.mean(sims))
    z = (self_sim - 0.67) / 0.08
    return float(z), self_sim, len(others)


def compute_face_identity_score(
    image_bgr: np.ndarray,
    face_bbox_xyxy_pixel: Sequence[float],
    all_faces: Optional[List[Dict[str, Any]]] = None,
    iou_thresh: float = 0.30,
) -> Dict[str, Any]:
    """Score a single face region against all OTHER faces in the same image.

    Args:
        image_bgr: full image (BGR, HxWx3).
        face_bbox_xyxy_pixel: target face bbox in pixel coords [x0,y0,x1,y1].
        all_faces: optional cached output of ``detect_all_faces`` for this
            image (avoids re-running detection).
        iou_thresh: minimum IoU between the requested bbox and the detected
            face to consider them the "same" face.

    Returns dict with keys ``identity_mismatch_z`` (float),
    ``self_similarity`` (float in [-1,1]), ``neighbour_count`` (int).
    Returns calibration values (z=0, self_sim=1, neigh=0) when the InsightFace
    backend is unavailable OR when no matching detected face is found OR when
    only a single face exists in the image.
    """
    if all_faces is None:
        all_faces = detect_all_faces(image_bgr)
    if not all_faces:
        return {
            "identity_mismatch_z": 0.0,
            "self_similarity": 1.0,
            "neighbour_count": 0
        }
    # Match target bbox to a detected face by IoU.
    best_idx, best_iou = -1, 0.0
    for i, f in enumerate(all_faces):
        v = _bbox_iou(face_bbox_xyxy_pixel, f["bbox_px"])
        if v > best_iou:
            best_iou, best_idx = v, i
    if best_idx < 0 or best_iou < iou_thresh:
        # The face we want isn't one InsightFace detected. We could try to
        # crop+align with landmarks=None, but ArcFace requires landmarks for
        # the affine warp, so a fallback would be unreliable. Return neutral.
        return {
            "identity_mismatch_z": 0.0,
            "self_similarity": 1.0,
            "neighbour_count": 0
        }
    target = all_faces[best_idx]
    others = [
        all_faces[i]["embedding"] for i in range(len(all_faces))
        if i != best_idx
    ]
    z, sim, n = _identity_stats(target["embedding"], others)
    return {
        "identity_mismatch_z": z,
        "self_similarity": sim,
        "neighbour_count": n
    }


def run(image: str) -> Dict[str, Any]:
    """Registry entry — read image from disk, return face_identity dict.

    All faces in the image are returned with their own identity-mismatch
    z-scores (each compared to ALL OTHER faces). Bboxes are normalised to
    [0,1] xyxy.
    """
    import cv2
    img = cv2.imread(str(image))
    if img is None:
        return {"face_identity": []}
    faces = detect_all_faces(img)
    if not faces:
        return {"face_identity": []}
    H, W = img.shape[:2]
    out: List[Dict[str, Any]] = []
    for i, f in enumerate(faces):
        others = [faces[j]["embedding"] for j in range(len(faces)) if j != i]
        z, sim, n = _identity_stats(f["embedding"], others)
        bb = f["bbox_px"]
        out.append({
            "bbox": [
                max(0.0, min(1.0, bb[0] / W)),
                max(0.0, min(1.0, bb[1] / H)),
                max(0.0, min(1.0, bb[2] / W)),
                max(0.0, min(1.0, bb[3] / H)),
            ],
            "identity_mismatch_z":
            z,
            "self_similarity":
            sim,
            "neighbour_count":
            n,
            "det_score":
            f["det_score"],
        })
    return {"face_identity": out}


__all__ = [
    "compute_face_identity_score",
    "detect_all_faces",
    "run",
]
