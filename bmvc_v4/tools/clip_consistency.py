"""CLIP-based semantic consistency tool for ID-card face <-> printed-attribute mismatch.

Designed for FantasyID face-swap detection: when a face crop is paired with a name,
gender, hair colour, eye colour, or nationality, large semantic deltas in CLIP
cosine space are a strong (but noisy) cue that the photo was swapped.

Usage:
    from bmvc_v4.tools.clip_consistency import CLIPConsistency
    clip = CLIPConsistency()
    out  = clip.auto_check(face_pil, {"name": "Rajesh Singh", "locale": "Indian",
                                       "gender": "M", "hair": "black",
                                       "eyes": "brown", "nationality": "India"})
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Optional, Union

import torch
import torch.nn.functional as F
from PIL import Image


from transformers import CLIPModel, CLIPProcessor  # noqa: E402

# ---------- model resolution ----------------------------------------------------

_LOCAL_CANDIDATES = [
    Path(p) for p in [os.environ.get("TAMPERLENS_CLIP_PATH", "")] if p
] + [
    Path.home() / "models" / "clip-vit-base-patch32",
    Path.home() / "models" / "clip-vit-base-patch16",
]

_HUB_FALLBACKS = [
    "openai/clip-vit-base-patch32",
    "openai/clip-vit-base-patch16",
    "laion/CLIP-ViT-B-32-laion2B-s34B-b79K",
]


def _resolve_model_path(user_path: Optional[str] = None) -> str:
    if user_path and Path(user_path).exists():
        return user_path
    # First pass: prefer safetensors snapshots (torch>=2.6 required for .bin)
    for p in _LOCAL_CANDIDATES:
        if p.exists() and (p / "config.json").exists() and (
                p / "model.safetensors").exists():
            return str(p)
    # Second pass: accept .bin only if nothing better
    for p in _LOCAL_CANDIDATES:
        if p.exists() and (p / "config.json").exists() and (
                p / "pytorch_model.bin").exists():
            return str(p)
    # last resort: let HF resolve from cache by repo id
    for repo in _HUB_FALLBACKS:
        try:
            CLIPProcessor.from_pretrained(repo)
            return repo
        except Exception:
            continue
    raise RuntimeError(
        "No usable CLIP checkpoint found. Place weights at "
        "~/models/clip-vit-base-patch32 or pre-download into HF cache.")


# ---------- gender / attribute prompt vocabulary --------------------------------

_MALE = {"m", "male", "man", "boy"}
_FEMALE = {"f", "female", "woman", "girl"}


def _normalize_gender(g: str) -> str:
    g2 = (g or "").strip().lower()
    if g2 in _MALE:
        return "male"
    if g2 in _FEMALE:
        return "female"
    return g2 or "person"


# ---------- main class ----------------------------------------------------------


class CLIPConsistency:
    """Per-attribute cosine scores between an aligned face crop and printed values.

    All score methods return a calibrated cosine in [-1, 1] computed as
        cos(image, "<positive prompt>") - cos(image, "<neutral prompt>")
    which removes the strong CLIP face-photo prior so that the residual reflects
    the *attribute* signal rather than "is this a portrait at all?".
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        device: Optional[str] = None,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        self.model_path = _resolve_model_path(model_path)
        self.device = device or ("cuda"
                                 if torch.cuda.is_available() else "cpu")
        self.dtype = dtype

        self.processor = CLIPProcessor.from_pretrained(self.model_path)
        self.model = (CLIPModel.from_pretrained(self.model_path,
                                                torch_dtype=dtype).to(
                                                    self.device).eval())

    # ---- low-level encoders ----------------------------------------------------

    @torch.no_grad()
    def _encode_image(self, image: Union[Image.Image, str,
                                         Path]) -> torch.Tensor:
        if isinstance(image, (str, Path)):
            image = Image.open(image).convert("RGB")
        elif image.mode != "RGB":
            image = image.convert("RGB")
        px = self.processor(images=image, return_tensors="pt").to(self.device)
        feats = self.model.get_image_features(**px)
        return F.normalize(feats, dim=-1)

    @torch.no_grad()
    def _encode_text(self, prompts):
        if isinstance(prompts, str):
            prompts = [prompts]
        tok = self.processor(text=prompts,
                             return_tensors="pt",
                             padding=True,
                             truncation=True).to(self.device)
        feats = self.model.get_text_features(**tok)
        return F.normalize(feats, dim=-1)

    def _cos(self, img_emb: torch.Tensor, prompt: str) -> float:
        """Raw cosine similarity in [-1, 1] between image and one text prompt.

        We return the *raw* CLIP cosine rather than a delta against a neutral
        prompt because tau (default 0.15) is calibrated on raw image-text
        cosines (typical range ~0.18-0.32 for matching pairs).
        """
        txt = self._encode_text([prompt])
        return float((img_emb @ txt.T).squeeze().item())

    # ---- public API ------------------------------------------------------------

    def face_name_score(self,
                        face_crop,
                        name: str,
                        locale: Optional[str] = None) -> float:
        """Raw cosine in [-1, 1] between face and a "named person" prompt.

        Drops when the face's demographic priors disagree with the name + locale
        pair (e.g. East-Asian face with "Rajesh Singh" + Indian).
        """
        img = self._encode_image(face_crop)
        loc = (locale or "").strip()
        if loc:
            prompt = f"a photo of a {loc} person named {name}"
        else:
            prompt = f"a photo of a person named {name}"
        return self._cos(img, prompt)

    def face_gender_score(self, face_crop, claimed_gender: str) -> float:
        """Raw cosine between face and the claimed-gender prompt."""
        img = self._encode_image(face_crop)
        g = _normalize_gender(claimed_gender)
        return self._cos(img, f"a photo of a {g} person")

    def face_attribute_score(
            self,
            face_crop,
            hair: Optional[str] = None,
            eyes: Optional[str] = None) -> Dict[str, Optional[float]]:
        """Per-attribute raw cosines for hair colour and eye colour."""
        img = self._encode_image(face_crop)
        out: Dict[str, Optional[float]] = {"hair_cos": None, "eyes_cos": None}
        if hair:
            out["hair_cos"] = self._cos(
                img, f"a photo of a person with {hair.strip()} hair")
        if eyes:
            out["eyes_cos"] = self._cos(
                img, f"a photo of a person with {eyes.strip()} eyes")
        return out

    def face_nationality_score(self, face_crop, country: str) -> float:
        """Raw cosine between face and a "person from <country>" prompt."""
        img = self._encode_image(face_crop)
        c = (country or "").strip()
        return self._cos(img, f"a photo of a person from {c}")

    # ---- composite -------------------------------------------------------------

    def auto_check(
        self,
        face_crop,
        card_attrs: Dict[str, Optional[str]],
        tau: float = 0.15,
    ) -> Dict:
        """Run every applicable sub-score and flag suspect when >1 falls below tau.

        Args:
            face_crop:   PIL image / path of the aligned face region.
            card_attrs:  dict with optional keys
                         {name, locale, gender, hair, eyes, nationality}.
            tau:         per-score threshold below which a cue counts as "low".

        Returns:
            {"scores": {...}, "suspect": bool, "evidence": str}
        """
        scores: Dict[str, float] = {}

        name = card_attrs.get("name")
        if name:
            scores["name"] = self.face_name_score(face_crop, name,
                                                  card_attrs.get("locale"))

        gender = card_attrs.get("gender")
        if gender:
            scores["gender"] = self.face_gender_score(face_crop, gender)

        attr = self.face_attribute_score(face_crop, card_attrs.get("hair"),
                                         card_attrs.get("eyes"))
        for k, v in attr.items():
            if v is not None:
                scores[k.replace("_cos", "")] = v

        nat = card_attrs.get("nationality")
        if nat:
            scores["nationality"] = self.face_nationality_score(face_crop, nat)

        low = [k for k, v in scores.items() if v < tau]
        suspect = len(low) > 1

        if suspect:
            parts = [f"{k}={scores[k]:+.3f}" for k in low]
            evidence = ("CLIP semantic mismatch on " + ", ".join(low) +
                        f" (tau={tau:.2f}): " + "; ".join(parts))
        elif low:
            evidence = (
                f"single weak cue on {low[0]} ({scores[low[0]]:+.3f}); "
                "below tau but insufficient on its own")
        else:
            evidence = "all CLIP semantic checks pass"

        return {"scores": scores, "suspect": suspect, "evidence": evidence}
