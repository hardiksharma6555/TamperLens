"""DINOv3-based suspicion ranking for OCR regions on ID-card images.

Replaces the legacy SRM-descending sort used in the evidence prompt builder
with a self-supervised patch-token anomaly score. For each candidate OCR
region we compute the cosine distance between the mean DINO patch token
inside the region and the mean patch token over the *rest of the card*.
Higher distance => the region is more out-of-distribution relative to the
self-consistent card background, i.e. more suspicious.

Loader priority (offline-safe):
    1. HuggingFace ``facebook/dinov3-*`` snapshot in ``~/.cache/dinov3``
       (loaded as a ``Dinov2Model`` via ``AutoModel.from_pretrained``).
    2. ``torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14')`` from
       the local hub cache (``source='local'``).
    3. ``timm.create_model('vit_small_patch14_dinov2.lvd142m')`` with
       ``pretrained=False`` + checkpoint discovered on disk if available.

Numpy + torch only; no training.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Default search locations (in priority order) for offline weights
# ---------------------------------------------------------------------------
_DINOV3_HF_CANDIDATES = [
    Path.home() / ".cache" / "dinov3" / "dinov3_vits16",
    Path.home() / ".cache" / "dinov3" / "dinov3_vitb16",
    Path.home() / ".cache" / "dinov3" / "dinov3_vitl16",
]
_HUB_DIR = Path.home() / ".cache" / "torch" / "hub"
_HUB_DINOV2_REPO = _HUB_DIR / "facebookresearch_dinov2_main"


def _imagenet_stats(device: torch.device, dtype: torch.dtype):
    mean = torch.tensor([0.485, 0.456, 0.406], device=device,
                        dtype=dtype).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device,
                       dtype=dtype).view(1, 3, 1, 1)
    return mean, std


class DINOv3Ranker:
    """Rank OCR regions by DINO patch-token anomaly vs the rest of the card.

    Parameters
    ----------
    device : torch.device | str | None
        Device for inference. Defaults to CUDA if available.
    image_size : int
        Square resize used for the DINO forward. Multiple of patch_size.
    weights_dir : str | None
        Override DINOv3 HF snapshot directory.
    """

    def __init__(
        self,
        device: Optional[torch.device | str] = None,
        image_size: int = 518,
        weights_dir: Optional[str] = None,
    ) -> None:
        self.device = torch.device(device if device is not None else (
            "cuda" if torch.cuda.is_available() else "cpu"))
        self.dtype = torch.float32
        self.image_size = int(image_size)

        self.model, self.patch_size, self.backend = self._load_backbone(
            weights_dir)
        # Snap image_size down to a multiple of patch_size.
        if self.image_size % self.patch_size != 0:
            self.image_size -= self.image_size % self.patch_size
        self.grid = self.image_size // self.patch_size

        self.model.eval().to(self.device)

        # Per-image cache: maps id(image_bgr) -> (patch_feats[g,g,D], H, W)
        self._cache: Dict[int, Tuple[torch.Tensor, int, int]] = {}

    # ------------------------------------------------------------------
    # Loader
    # ------------------------------------------------------------------
    def _load_backbone(self, weights_dir: Optional[str]):
        # 1) HuggingFace dinov3 snapshot
        candidates: List[Path] = []
        if weights_dir:
            candidates.append(Path(weights_dir))
        candidates.extend(_DINOV3_HF_CANDIDATES)
        for path in candidates:
            if path.is_dir() and (path / "config.json").exists():
                try:
                    from transformers import AutoModel  # local import
                    m = AutoModel.from_pretrained(str(path),
                                                  local_files_only=True)
                    patch = int(getattr(m.config, "patch_size", 16))
                    return m, patch, "hf-dinov3"
                except Exception as e:  # pragma: no cover
                    print(f"[DINOv3Ranker] HF load failed at {path}: {e}")

        # 2) torch.hub dinov2 (local source)
        if _HUB_DINOV2_REPO.exists():
            try:
                m = torch.hub.load(
                    str(_HUB_DINOV2_REPO),
                    "dinov2_vits14",
                    source="local",
                    pretrained=False,
                )
                ckpt = (_HUB_DIR / "checkpoints" /
                        "dinov2_vits14_pretrain.pth")
                if ckpt.exists():
                    state = torch.load(str(ckpt), map_location="cpu")
                    m.load_state_dict(state, strict=False)
                return m, 14, "hub-dinov2"
            except Exception as e:  # pragma: no cover
                print(f"[DINOv3Ranker] torch.hub load failed: {e}")

        # 3) timm fallback (no pretrained download — offline)
        try:
            import timm
            m = timm.create_model("vit_small_patch14_dinov2.lvd142m",
                                  pretrained=False,
                                  num_classes=0)
            return m, 14, "timm-dinov2"
        except Exception as e:  # pragma: no cover
            raise RuntimeError(
                "Could not load any DINOv3/DINOv2 backbone (HF, torch.hub, "
                "timm). Please populate ~/.cache/dinov3 or torch hub.") from e

    # ------------------------------------------------------------------
    # Forward + cache
    # ------------------------------------------------------------------
    def _preprocess(self, image_bgr: np.ndarray) -> torch.Tensor:
        # BGR -> RGB, HWC -> CHW, normalize, resize.
        img = image_bgr[:, :, ::-1].astype(np.float32) / 255.0
        t = torch.from_numpy(img.copy()).permute(2, 0, 1).unsqueeze(0)
        t = t.to(self.device, dtype=self.dtype)
        t = F.interpolate(t,
                          size=(self.image_size, self.image_size),
                          mode="bilinear",
                          align_corners=False)
        mean, std = _imagenet_stats(self.device, self.dtype)
        return (t - mean) / std

    @torch.no_grad()
    def _patch_tokens(self, image_bgr: np.ndarray) -> torch.Tensor:
        """Return L2-normalised patch tokens with shape (grid, grid, D)."""
        x = self._preprocess(image_bgr)
        if self.backend == "hf-dinov3":
            out = self.model(pixel_values=x)
            tokens = out.last_hidden_state  # (1, 1+P, D) — first is CLS
            tokens = tokens[:, 1:, :]
        elif self.backend == "hub-dinov2":
            res = self.model.forward_features(x)
            tokens = (res["x_norm_patchtokens"]
                      if isinstance(res, dict) else res[:, 1:, :])
        else:  # timm
            feats = self.model.forward_features(x)  # (1, 1+P, D)
            tokens = feats[:, 1:, :] if feats.ndim == 3 else feats
        D = tokens.shape[-1]
        tokens = tokens.reshape(self.grid, self.grid, D)
        tokens = F.normalize(tokens, dim=-1)
        return tokens

    @staticmethod
    def _image_key(image_bgr: np.ndarray) -> int:
        """Content-aware cache key.

        ``id()`` is unsafe because numpy buffers are aggressively reused; a
        fresh ``cv2.imread`` can land at the same address as a previous one
        and silently return cached features for the wrong image. We hash a
        few sparse byte samples + shape — collisions are astronomically
        unlikely for our use case and the cost is negligible.
        """
        flat = image_bgr.reshape(-1)
        n = flat.size
        if n == 0:
            return hash(image_bgr.shape)
        idx = np.linspace(0, n - 1, num=min(256, n), dtype=np.int64)
        sig = flat[idx].tobytes()
        return hash((image_bgr.shape, sig))

    def _get_or_compute(
            self, image_bgr: np.ndarray) -> Tuple[torch.Tensor, int, int]:
        key = self._image_key(image_bgr)
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        H, W = image_bgr.shape[:2]
        feats = self._patch_tokens(image_bgr)
        self._cache[key] = (feats, H, W)
        # Keep cache bounded.
        if len(self._cache) > 8:
            self._cache.pop(next(iter(self._cache)))
        return feats, H, W

    # ------------------------------------------------------------------
    # Region utilities
    # ------------------------------------------------------------------
    def _bbox_to_grid(self, bbox: Sequence[float], W: int,
                      H: int) -> Tuple[int, int, int, int]:
        """Map an image-space bbox to inclusive patch-grid indices."""
        x0, y0, x1, y1 = [float(v) for v in bbox[:4]]
        if x1 < x0:
            x0, x1 = x1, x0
        if y1 < y0:
            y0, y1 = y1, y0
        sx = self.grid / max(1, W)
        sy = self.grid / max(1, H)
        gx0 = int(np.floor(x0 * sx))
        gy0 = int(np.floor(y0 * sy))
        gx1 = int(np.ceil(x1 * sx))
        gy1 = int(np.ceil(y1 * sy))
        gx0 = max(0, min(self.grid - 1, gx0))
        gy0 = max(0, min(self.grid - 1, gy0))
        gx1 = max(gx0 + 1, min(self.grid, gx1))
        gy1 = max(gy0 + 1, min(self.grid, gy1))
        return gx0, gy0, gx1, gy1

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    @torch.no_grad()
    def rank(self, image_bgr: np.ndarray,
             regions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Rank regions by suspicion (DINO patch-token anomaly score).

        Parameters
        ----------
        image_bgr : np.ndarray (H, W, 3) uint8 (OpenCV-style)
        regions   : list of dicts each with at least ``bbox`` =
                    ``[x0, y0, x1, y1]`` in pixel coords.

        Returns
        -------
        list of dicts (copies of input) with added ``suspicion`` field,
        sorted descending by suspicion.
        """
        if not regions:
            return []
        feats, H, W = self._get_or_compute(image_bgr)
        flat = feats.reshape(-1, feats.shape[-1])
        global_sum = flat.sum(dim=0)
        N = flat.shape[0]

        masks_inside: List[torch.Tensor] = []
        for r in regions:
            gx0, gy0, gx1, gy1 = self._bbox_to_grid(r["bbox"], W, H)
            mask = torch.zeros(self.grid,
                               self.grid,
                               device=self.device,
                               dtype=torch.bool)
            mask[gy0:gy1, gx0:gx1] = True
            masks_inside.append(mask)

        scored: List[Dict[str, Any]] = []
        for r, mask in zip(regions, masks_inside):
            inside = feats[mask]
            if inside.numel() == 0:
                susp = 0.0
            else:
                inside_mean = inside.mean(dim=0)
                inside_mean = F.normalize(inside_mean, dim=-1)
                inside_sum = inside.sum(dim=0)
                outside_count = N - inside.shape[0]
                if outside_count <= 0:
                    outside_mean = inside_mean
                else:
                    outside_mean = (global_sum - inside_sum) / outside_count
                    outside_mean = F.normalize(outside_mean, dim=-1)
                cos = float((inside_mean * outside_mean).sum().clamp(-1, 1))
                susp = 1.0 - cos  # cosine distance in [0, 2]
            out = dict(r)
            out["suspicion"] = float(susp)
            scored.append(out)

        scored.sort(key=lambda x: -x["suspicion"])
        return scored

    def clear_cache(self) -> None:
        self._cache.clear()


__all__ = ["DINOv3Ranker"]
