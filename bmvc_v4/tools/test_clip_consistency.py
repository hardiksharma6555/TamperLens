"""Smoke test for clip_consistency on 3 FantasyID samples.

Picks:
  1 bonafide  - expect every score above tau (suspect=False)
  2 face-swap - expect at least one score < tau (ideally suspect=True)

The "face crop" is extracted from each card image using the face bbox from the
per-image JSON sidecar.  Nationality / locale are derived from the filename
prefix; gender comes from `person_info.gender`.  Hair / eyes are *not* present
in FantasyID annotations, so we leave them unset (the tool tolerates missing
keys).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

from PIL import Image

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR.parent.parent))

from bmvc_v4.tools.clip_consistency import CLIPConsistency  # noqa: E402

# ---------- nationality / first-name lookup keyed on filename prefix -----------

_LOCALE = {
    "arabic": ("Arab", "Saudi Arabia"),
    "chinese": ("Chinese", "China"),
    "french": ("French", "France"),
    "indian": ("Indian", "India"),
    "portugal": ("Portuguese", "Portugal"),
    "turkiye": ("Turkish", "Turkey"),
    "ukraine": ("Ukrainian", "Ukraine"),
    "usa": ("American", "USA"),
    "japanese": ("Japanese", "Japan"),
    "korean": ("Korean", "South Korea"),
}


def parse_prefix(image_path: str) -> Tuple[str, str]:
    """Return (locale_adjective, country) inferred from filename prefix."""
    name = Path(image_path).stem.lower()
    prefix = name.split("-", 1)[0]
    return _LOCALE.get(prefix, ("", ""))


# ---------- sidecar -> (face_crop, card_attrs) ---------------------------------


def load_card(json_path: Path) -> Optional[Tuple[Image.Image, Dict[str, str]]]:
    sidecar = json.loads(json_path.read_text())
    image_path = json_path.with_suffix(".jpg")
    if not image_path.exists():
        image_path = json_path.with_suffix(".png")
    if not image_path.exists():
        return None

    pil = Image.open(image_path).convert("RGB")

    face_box = None
    name_val = None
    for r in sidecar.get("regions", []):
        f = r.get("region_attributes", {}).get("field_name", "")
        s = r.get("shape_attributes", {})
        if f == "face" and face_box is None:
            face_box = (s["x"], s["y"], s["x"] + s["width"],
                        s["y"] + s["height"])
        if f in ("name", "name_en") and name_val is None:
            name_val = r["region_attributes"].get("val")

    if face_box is None:
        return None
    face_crop = pil.crop(face_box)

    locale, country = parse_prefix(str(image_path))
    attrs = {
        "name": name_val,
        "locale": locale,
        "gender": sidecar.get("person_info", {}).get("gender"),
        "nationality": country,
    }
    return face_crop, attrs


# ---------- sample selection ---------------------------------------------------

ROOT = Path(os.environ.get("TAMPERLENS_DATA", "data")) / "FantasyID" / "train"

CANDIDATES = {
    # genuine card with matching face -> expect every cosine >= tau
    "bonafide": [
        ROOT / "bonafide" / "scan" / "chinese-NF-1072.json",
        ROOT / "bonafide" / "scan" / "arabic-003_03.json",
    ],
    # digital_1 swap: face replaced from facelab_london (Caucasian-skewed pool)
    # while the card is printed as "indian-…" -> demographic mismatch expected
    "face_swap_1": [
        ROOT / "attack" / "digital_1" / "scan" / "indian-038_03.json",
        ROOT / "attack" / "digital_1" / "scan" / "arabic-003_03.json",
    ],
    # digital_2 swap on a Chinese card -> often lowers nationality cosine
    "face_swap_2": [
        ROOT / "attack" / "digital_2" / "scan" / "chinese-NF-1042.json",
        ROOT / "attack" / "digital_2" / "scan" / "indian-038_03.json",
    ],
}


def first_existing(paths):
    for p in paths:
        if p.exists():
            return p
    return None


def main() -> int:
    print("[1/3] loading CLIP …", flush=True)
    clip = CLIPConsistency()
    print(f"      model: {clip.model_path}")
    print(f"      device: {clip.device}\n")

    for label, paths in CANDIDATES.items():
        jp = first_existing(paths)
        if jp is None:
            print(f"[{label}] no sample available, skipping")
            continue
        pack = load_card(jp)
        if pack is None:
            print(f"[{label}] {jp.name}: could not load face crop")
            continue
        face_crop, attrs = pack

        print(f"[{label}] {jp.name}")
        print(f"  attrs: {attrs}")
        out = clip.auto_check(face_crop, attrs, tau=0.15)
        for k, v in out["scores"].items():
            print(f"  {k:>12s}: {v:+.4f}")
        print(f"  suspect : {out['suspect']}")
        print(f"  evidence: {out['evidence']}\n")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
