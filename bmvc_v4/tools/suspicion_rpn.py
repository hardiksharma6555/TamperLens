"""SuspicionRPN: learned per-region suspicion scorer.

DINOv3-small frozen backbone + linear head trained on per-region
altered/original labels from FID + OSTF GT. Replaces v1-v3's
SRM-descending region ordering with a calibrated learned score.

Loader fallback chain (matches A7):
    1. torch.hub('facebookresearch/dinov3', 'dinov3_vits16')
    2. timm.create_model('vit_small_patch16_224.dino', pretrained=True)
    3. torch.hub('facebookresearch/dinov2', 'dinov2_vits14') as last resort

All produce 384-d CLS embeddings.
"""

from __future__ import annotations

import io
import logging
from pathlib import Path
from typing import Iterable, List, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms as T

LOG = logging.getLogger("suspicion_rpn")

EMBED_DIM = 384
INPUT_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# --------------------------------------------------------------------------- #
# Backbone loading
# --------------------------------------------------------------------------- #
import os


# Local-cache search paths (same priority as A7's dinov3_rank.py)
_DINOV3_HF_CANDIDATES = [
    Path.home() / ".cache" / "dinov3" / "dinov3_vits16",
    Path.home() / ".cache" / "dinov3" / "dinov3_vitb16",
    Path.home() / ".cache" / "dinov3" / "dinov3_vitl16",
]
_HUB_DIR = Path.home() / ".cache" / "torch" / "hub"
_HUB_DINOV2_REPO = _HUB_DIR / "facebookresearch_dinov2_main"


def load_dinov3_backbone() -> nn.Module:
    """Return a frozen DINOv3 / DINOv2 backbone producing CLS embeddings.

    Tries local caches first (offline-friendly), then falls through to hub /
    timm hub downloads. Output dim is auto-projected to 384 by
    `_BackboneWrapper` if the underlying backbone differs.
    """
    last_err: Exception | None = None

    # 1) Local HF DINOv3 snapshot (cached at ~/.cache/dinov3/dinov3_vit*16)
    for path in _DINOV3_HF_CANDIDATES:
        if path.is_dir() and (path / "config.json").exists():
            try:
                from transformers import AutoModel
                backbone = AutoModel.from_pretrained(str(path),
                                                     local_files_only=True)
                LOG.info("Loaded backbone via HF local %s", path)
                return _wrap_backbone(backbone, source=f"hf-{path.name}")
            except Exception as exc:
                LOG.warning("HF local load failed at %s: %s", path, exc)
                last_err = exc

    # 2) Local torch.hub DINOv2 repo + cached .pth
    if _HUB_DINOV2_REPO.exists():
        try:
            backbone = torch.hub.load(
                str(_HUB_DINOV2_REPO),
                "dinov2_vits14",
                source="local",
                pretrained=False,
            )
            ckpt = _HUB_DIR / "checkpoints" / "dinov2_vits14_pretrain.pth"
            if not ckpt.exists():
                # fall back to vitl14 if vits14 weights not cached
                ckpt = _HUB_DIR / "checkpoints" / "dinov2_vitl14_pretrain.pth"
                if ckpt.exists():
                    backbone = torch.hub.load(
                        str(_HUB_DINOV2_REPO),
                        "dinov2_vitl14",
                        source="local",
                        pretrained=False,
                    )
            if ckpt.exists():
                state = torch.load(str(ckpt), map_location="cpu")
                backbone.load_state_dict(state, strict=False)
                LOG.info("Loaded backbone via torch.hub local + %s", ckpt.name)
                return _wrap_backbone(backbone, source="hub-dinov2-local")
        except Exception as exc:
            LOG.warning("torch.hub local load failed: %s", exc)
            last_err = exc

    # 3) DINOv3 via torch.hub (needs network access)
    try:
        backbone = torch.hub.load("facebookresearch/dinov3",
                                  "dinov3_vits16",
                                  pretrained=True)
        LOG.info("Loaded backbone via torch.hub:facebookresearch/dinov3")
        return _wrap_backbone(backbone, source="dinov3_hub")
    except Exception as exc:
        LOG.warning("dinov3 hub load failed (%s); falling back to timm", exc)
        last_err = exc

    # 4) timm with cached weights (offline-safe if weights already pulled)
    try:
        import timm
        backbone = timm.create_model(
            "vit_small_patch16_224.dino",
            pretrained=True,
            num_classes=0,
        )
        LOG.info("Loaded backbone via timm:vit_small_patch16_224.dino")
        return _wrap_backbone(backbone, source="timm")
    except Exception as exc:
        LOG.warning("timm load failed (%s); falling back to DINOv2", exc)
        last_err = exc

    raise RuntimeError(
        f"Could not load any DINO backbone. Last error: {last_err}")


class _BackboneWrapper(nn.Module):
    """Normalises backbone output to a [B, 384] CLS embedding."""

    def __init__(self, backbone: nn.Module, source: str) -> None:
        super().__init__()
        self.backbone = backbone
        self.source = source
        # Freeze all backbone params.
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        self.backbone.eval()

    def train(self, mode: bool = True):  # keep backbone in eval mode always
        super().train(mode)
        self.backbone.eval()
        return self

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.backbone(x)
        # HF Dinov2Model returns BaseModelOutputWithPooling (dict-like) with
        # .last_hidden_state and .pooler_output. torch.hub DINOv2 returns
        # tensor or dict with x_norm_clstoken/cls_token. timm returns tensor.
        if hasattr(out, "pooler_output") and out.pooler_output is not None:
            out = out.pooler_output  # [B, D]
        elif hasattr(out, "last_hidden_state"):
            out = out.last_hidden_state  # [B, T, D]
        elif isinstance(out, dict):
            out = (out.get("x_norm_clstoken") or out.get("cls_token")
                   or out.get("pooler_output") or out.get("last_hidden_state"))
        if out is None:
            raise RuntimeError("Backbone returned no usable embedding")
        if out.dim() == 3:  # [B, T, D] -> take CLS token
            out = out[:, 0]
        if out.shape[-1] != EMBED_DIM:
            # project to 384 if backbone differs (e.g. dinov2_vits14 = 384 too)
            if not hasattr(self, "_proj"):
                self._proj = nn.Linear(out.shape[-1], EMBED_DIM,
                                       bias=False).to(out.device)
                for p in self._proj.parameters():
                    p.requires_grad_(False)
            out = self._proj(out)
        return out


def _wrap_backbone(backbone: nn.Module, source: str) -> _BackboneWrapper:
    return _BackboneWrapper(backbone, source=source)


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
class SuspicionRPN(nn.Module):
    """Frozen DINO backbone + linear head producing a scalar suspicion logit."""

    def __init__(
        self,
        backbone: nn.Module | None = None,
        dropout: float = 0.1,
        embed_dim: int = EMBED_DIM,
    ) -> None:
        super().__init__()
        self.backbone = backbone if backbone is not None else load_dinov3_backbone(
        )
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(embed_dim, 1)

    # ------------------------------------------------------------------ #
    def forward(self, crops: torch.Tensor) -> torch.Tensor:
        """crops: [B, 3, 224, 224] float tensor (already normalised).

        Returns suspicion logits of shape [B] (unnormalised).
        """
        if crops.dim() == 3:
            crops = crops.unsqueeze(0)
        feats = self.backbone(crops)  # [B, 384], no_grad inside
        feats = self.dropout(feats)
        logits = self.head(feats).squeeze(-1)
        return logits

    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def score(
        self,
        image: str | Path | Image.Image,
        regions: Sequence[dict],
        device: str | torch.device = "cpu",
        batch_size: int = 32,
    ) -> List[dict]:
        """Score every `region` and return them sorted DESC by suspicion.

        Args:
            image: path or PIL.Image (full image, RGB).
            regions: iterable of dicts each containing key 'bbox' = [x0, y0, x1, y1]
                in image pixel coords.
            device: device to move tensors to.
            batch_size: number of crops per forward pass.

        Returns:
            list of {'bbox': [...], 'suspicion': float, **extras}
            sorted descending by suspicion.
        """
        self.eval()
        pil = _ensure_pil(image)
        W, H = pil.size

        # build crops
        crop_tensors: list[torch.Tensor] = []
        meta: list[dict] = []
        for reg in regions:
            bbox = list(reg["bbox"])
            x0, y0, x1, y1 = _clip_bbox(bbox, W, H)
            if x1 <= x0 or y1 <= y0:
                # degenerate: still score with a tiny center patch
                cx, cy = W // 2, H // 2
                x0, y0, x1, y1 = cx - 1, cy - 1, cx + 1, cy + 1
            crop = pil.crop((x0, y0, x1, y1))
            crop_tensors.append(_PREPROCESS(crop))
            meta.append({**reg, "bbox": [x0, y0, x1, y1]})

        if not crop_tensors:
            return []

        device_t = torch.device(device)
        self.to(device_t)
        scores: list[float] = []
        for i in range(0, len(crop_tensors), batch_size):
            batch = torch.stack(crop_tensors[i:i + batch_size]).to(device_t)
            logits = self.forward(batch)
            scores.extend(torch.sigmoid(logits).detach().cpu().tolist())

        out = []
        for m, s in zip(meta, scores):
            entry = dict(m)
            entry["suspicion"] = float(s)
            out.append(entry)
        out.sort(key=lambda r: r["suspicion"], reverse=True)
        return out

    # ------------------------------------------------------------------ #
    def save(self, path: str | Path) -> None:
        """Save head weights only (backbone is pretrained + frozen)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        state = {
            "head_state": self.head.state_dict(),
            "embed_dim": self.head.in_features,
            "backbone_source": getattr(self.backbone, "source", "unknown"),
        }
        torch.save(state, path)

    def load(self, path: str | Path, strict: bool = True) -> "SuspicionRPN":
        state = torch.load(path, map_location="cpu")
        self.head.load_state_dict(state["head_state"], strict=strict)
        return self


# --------------------------------------------------------------------------- #
# Preprocessing helpers
# --------------------------------------------------------------------------- #
_PREPROCESS = T.Compose([
    T.Resize((INPUT_SIZE, INPUT_SIZE),
             interpolation=T.InterpolationMode.BILINEAR),
    T.ToTensor(),
    T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


def preprocess_crop(crop_pil: Image.Image) -> torch.Tensor:
    """Public helper: 224x224 ImageNet-normalised tensor for one crop."""
    return _PREPROCESS(crop_pil.convert("RGB"))


def _ensure_pil(image: str | Path | Image.Image) -> Image.Image:
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, (str, Path)):
        return Image.open(str(image)).convert("RGB")
    if isinstance(image, (bytes, bytearray)):
        return Image.open(io.BytesIO(image)).convert("RGB")
    raise TypeError(f"Unsupported image type: {type(image)}")


def _clip_bbox(bbox: Sequence[float], W: int,
               H: int) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = bbox
    x0 = max(0, min(int(round(x0)), W - 1))
    y0 = max(0, min(int(round(y0)), H - 1))
    x1 = max(0, min(int(round(x1)), W))
    y1 = max(0, min(int(round(y1)), H))
    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0
    return x0, y0, x1, y1


__all__ = [
    "SuspicionRPN",
    "load_dinov3_backbone",
    "preprocess_crop",
    "EMBED_DIM",
    "INPUT_SIZE",
]
