"""OCR-anchored per-line selection.

Reframes localization from "invent box coordinates" to "classify each
enumerated candidate region as tampered/clean". Final boxes are the candidate
(OCR/proposer) boxes of the selected regions, so they are always tight and the
model never abstains-or-floods: every region is enumerated (no abstain) and
each gets an independent decision (no flood).

Candidate regions come from either:
  * an evidence cache written by generate_fantasyid_evidence.py
    (regions[].bbox in pixel xyxy + features + per-region tamper labels,
    which become the SFT targets), via candidates_from_cache_entry(); or
  * the region proposer (pipeline.propose_regions), via
    candidates_from_regions().

This module is dependency-light (pure python) so it runs on CPU.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

FEATURES = [
    "ela_energy", "srm_energy", "noise_level", "contrast", "freq_ratio",
    "color_div"
]


# --------------------------------------------------------------------------- #
# Candidate construction
# --------------------------------------------------------------------------- #
def candidates_from_cache_entry(entry: Dict[str, Any], W: int,
                                H: int) -> List[Dict[str, Any]]:
    """Build the enumerated candidate list (sorted by SRM desc) from a cache
    entry. Returns regions with normalised xyxy boxes and the 6 features.
    `provenance`/`label` (the tamper GT) is kept only for building SFT targets;
    it is NOT shown to the model at inference.
    """
    regs = []
    for r in entry.get("regions", []):
        b = r["bbox"]
        regs.append({
            "bbox_norm": [b[0] / W, b[1] / H, b[2] / W, b[3] / H],
            "features": {
                k: float(r.get(k, 0.0))
                for k in FEATURES
            },
            "field_name":
            r.get("field_name", ""),
            "is_tampered": (r.get("provenance") == "altered")
            or (r.get("label") == 1),
        })
    regs.sort(key=lambda r: r["features"]["srm_energy"], reverse=True)
    return regs


def candidates_from_regions(
        regions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Build the candidate list from pipeline.propose_regions() output
    (computed from the image only). Sorted by SRM, descending."""
    key = {
        "ela_energy": "ELA",
        "srm_energy": "SRM",
        "noise_level": "Noise",
        "contrast": "Contrast",
        "freq_ratio": "Freq",
        "color_div": "Colour",
    }
    regs = []
    for r in regions:
        f = r.get("features") or {}
        regs.append({
            "bbox_norm": list(r["bbox_norm"]),
            "features": {k: float(f.get(v, 0.0))
                         for k, v in key.items()},
            "field_name": r.get("slot_type", ""),
            "is_tampered": False,
        })
    regs.sort(key=lambda r: r["features"]["srm_energy"], reverse=True)
    return regs


# --------------------------------------------------------------------------- #
# Prompt (selection form) + parser
# --------------------------------------------------------------------------- #
def format_selection_prompt(cands: List[Dict[str, Any]]) -> str:
    lines = ["CANDIDATE REGIONS (sorted by SRM, most suspicious first):"]
    for i, r in enumerate(cands, 1):
        f = r["features"]
        bb = r["bbox_norm"]
        nm = f" name={r['field_name']}" if r.get("field_name") else ""
        lines.append(
            f"R{i}{nm} bbox=({bb[0]:.3f},{bb[1]:.3f},{bb[2]:.3f},{bb[3]:.3f}) "
            f"ELA={f['ela_energy']:.3f} SRM={f['srm_energy']:.3f} "
            f"Noise={f['noise_level']:.3f} Contrast={f['contrast']:.3f} "
            f"Freq={f['freq_ratio']:.4f} Colour={f['color_div']:.3f}")
    lines.append(
        "\nDecide which regions are TAMPERED. Reply with the verdict and the "
        "tampered region ids only, e.g. `manipulated; R2, R5` or `authentic;` "
        "if none.")
    return "\n".join(lines)


_SEL_RE = re.compile(r"\bR(\d+)\b")
_LABEL_RE = re.compile(r"\b(manipulated|authentic|pristine)\b", re.I)


def parse_selection(text: str, n_cands: int) -> Tuple[str, List[int]]:
    """Return (label, [selected 1-based region indices]) clamped to [1, n_cands]."""
    lm = _LABEL_RE.search(text or "")
    label = "manipulated" if (
        lm and lm.group(1).lower() == "manipulated") else "pristine"
    idxs = sorted({
        int(n)
        for n in _SEL_RE.findall(text or "") if 1 <= int(n) <= n_cands
    })
    if not idxs:
        label = "pristine"
    return label, idxs


def resolve_boxes(selected_idx: List[int],
                  cands: List[Dict[str, Any]]) -> List[List[float]]:
    """Map selected 1-based region ids to their candidate (OCR) boxes."""
    return [
        cands[i - 1]["bbox_norm"] for i in selected_idx if 1 <= i <= len(cands)
    ]


# --------------------------------------------------------------------------- #
# SFT target (training) — the verbatim answer string the model should learn
# --------------------------------------------------------------------------- #
def sft_target(cands: List[Dict[str, Any]]) -> str:
    tampered = [i + 1 for i, r in enumerate(cands) if r["is_tampered"]]
    if not tampered:
        return "authentic;"
    return "manipulated; " + ", ".join(f"R{i}" for i in tampered)
