"""TamperLens inference pipeline — faithful implementation of Algorithm 1.

Six steps (paper Sec. 3):
  1. Region proposal           -> propose_regions()
  2. Per-region forensic feats -> computed from the image (region_features.py)
  3. Evidence pack assembly    -> build_evidence_pack()  (SRM-descending sort)
  4. Backbone + tool loop       -> run_agent_loop()       (VLM mode, needs GPU)
  5. Reasoning chain (6-step CoT) enforced by system_prompt.SYSTEM_PROMPT
  6. Detection + localization  -> parse + fuse_grounding()

Two execution modes:
  * mode="vlm"           : full agent loop with Qwen3-VL-8B + LoRA adapter (GPU).
  * mode="deterministic" : NO VLM. Verdict + grounding are produced purely by
                           the deterministic tools (proposer rules +
                           CrossFieldChecksum + Guilloche-Flow + TemplateCoherence).
                           Runs on CPU; used to measure the tool-only contribution
                           to localization that the paper attributes to the tools
                           ("violation bounding boxes are copied verbatim into the
                           Step 6 grounding output").

Both modes emit the SAME unified record consumed by
bmvc_v4/fair_bench/eval_unified.py:
    {"image_id", "label", "score", "boxes" (normalised xyxy in [0,1]),
     "box_scores", "mask"}
"""
from __future__ import annotations

import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO = str(Path(__file__).resolve().parents[2])
if REPO not in sys.path:
    sys.path.insert(0, REPO)


# --------------------------------------------------------------------------- #
# Step 1-2: region proposal + per-region features
# --------------------------------------------------------------------------- #
_MRZ_LINE_RE = re.compile(r"^[A-Z0-9<]+$")
# ICAO 9303 layouts: (number of lines, characters per line) -> TD type
_MRZ_LAYOUTS = {(2, 44): 3, (2, 36): 2, (3, 30): 1}


def _mrz_fields(regions: List[Dict[str, Any]]):
    """Join OCR lines that form a complete ICAO MRZ.

    Returns ({"mrz_line": str, "td_type": int}, union bbox_norm) when the
    MRZ-like lines match a TD1/TD2/TD3 layout exactly, else ({}, None).
    """
    lines = []
    for r in regions:
        t = (r.get("text") or "").replace(" ", "").upper()
        if "<" in t and _MRZ_LINE_RE.match(t):
            lines.append((r["bbox_norm"][1], t, r["bbox_norm"]))
    lines.sort(key=lambda x: x[0])
    lens = {len(t) for _, t, _ in lines}
    td = _MRZ_LAYOUTS.get((len(lines), lens.pop())) if len(lens) == 1 else None
    if td is None:
        return {}, None
    boxes = [b for _, _, b in lines]
    union = [min(b[0] for b in boxes), min(b[1] for b in boxes),
             max(b[2] for b in boxes), max(b[3] for b in boxes)]
    return {"mrz_line": "".join(t for _, t, _ in lines), "td_type": td}, union


def propose_regions(image_path: str) -> List[Dict[str, Any]]:
    """Run the face + text-line proposer and compute per-region features.

    Uses FantasyID/localization/m1_proposer.py (which returns a dict of faces,
    text lines and year slices) and flattens it into a list of region records:
        {"bbox": [x0,y0,x1,y1] pixels, "bbox_norm": [x0,y0,x1,y1] in [0,1],
         "slot_type": str, "text": str,
         "conf": float, "features": {ELA, SRM, Noise, Contrast, Freq, Colour}}
    Proposer diagnostics (backends used, backend errors) are available from
    `last_proposer_meta()` after the call. Everything is computed from the pixels of `image_path`.
    """
    import cv2
    from FantasyID.localization import m1_proposer
    from bmvc_v4.tamperlens.region_features import ImageMaps

    global _LAST_META
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"could not read image: {image_path}")
    H, W = img.shape[:2]
    prop = m1_proposer.propose_from_array(img)
    _LAST_META = dict(prop.get("meta", {}))
    maps = ImageMaps(img)

    raw: List[Tuple[str, Dict[str, Any]]] = []
    raw += [("face", f) for f in prop.get("faces", [])]
    raw += [(t.get("slot_type", "text_value"), t)
            for t in prop.get("text_lines", [])]
    raw += [("year", y) for y in prop.get("year_slices", [])]

    regions: List[Dict[str, Any]] = []
    for slot_type, item in raw:
        bb = item.get("bbox")
        if not bb or len(bb) != 4:
            continue
        x, y, w, h = (float(v) for v in bb)
        if w <= 1 or h <= 1:
            continue
        x0, y0 = max(0.0, x), max(0.0, y)
        x1, y1 = min(float(W), x + w), min(float(H), y + h)
        if x1 <= x0 or y1 <= y0:
            continue
        text = item.get("text", "") or ""
        regions.append({
            "bbox": [x0, y0, x1, y1],
            "bbox_norm": [x0 / W, y0 / H, x1 / W, y1 / H],
            "slot_type": slot_type,
            "text": text,
            "conf": float(item.get("conf", 0.0)),
            "features": maps.region_features([x0, y0, x1, y1]),
        })
    return regions


_LAST_META: Dict[str, Any] = {}


def last_proposer_meta() -> Dict[str, Any]:
    """Diagnostics (backends used, backend errors) of the last proposer call."""
    return dict(_LAST_META)


# --------------------------------------------------------------------------- #
# Step 3: evidence pack assembly (SRM-descending)
# --------------------------------------------------------------------------- #
def build_evidence_pack(
        regions: List[Dict[str, Any]]) -> Tuple[str, List[Dict[str, Any]]]:
    """Sort regions by SRM descending and render the structured prompt block.

    Returns (prompt_text, sorted_regions). Region order is preserved so the
    backbone's "Rk" citations line up with sorted_regions[k-1].
    """

    def srm_of(r: Dict[str, Any]) -> float:
        return float((r.get("features") or {}).get("SRM", 0.0))

    ordered = sorted(regions, key=srm_of, reverse=True)
    lines = ["EVIDENCE PACK (regions sorted by SRM, most suspicious first):"]
    for i, r in enumerate(ordered, 1):
        f = r.get("features") or {}
        bb = r.get("bbox_norm") or r.get("bbox")
        feat = ", ".join(f"{k}={float(f.get(k, 0.0)):.3f}"
                         for k in ("ELA", "SRM", "Noise", "Contrast", "Freq",
                                   "Colour"))
        extra = ""
        if r.get("slot_type") == "face" and "id_z" in f:
            extra = f", IdZ={float(f['id_z']):.2f}"
        lines.append(
            f"R{i} type={r.get('slot_type','text')} "
            f"bbox=({bb[0]:.3f},{bb[1]:.3f},{bb[2]:.3f},{bb[3]:.3f}), "
            f"{feat}{extra}")
    return "\n".join(lines), ordered


# --------------------------------------------------------------------------- #
# Step 6: grounding fusion
# --------------------------------------------------------------------------- #
def _xywh_to_xyxy_norm(b, W, H):
    x, y, w, h = b
    return [x / W, y / H, (x + w) / W, (y + h) / H]


def fuse_grounding(vlm_boxes_norm: List[List[float]],
                   tool_boxes_norm: List[List[float]],
                   iou_dedup: float = 0.5) -> List[List[float]]:
    """Merge VLM grounding boxes with deterministic tool violation boxes.

    The paper states the novel tools copy their violation boxes verbatim into
    the Step 6 grounding output, so the final box list is the union of the
    VLM-emitted boxes and the tool-emitted boxes (deduplicated by IoU).
    """

    def iou(a, b):
        x0 = max(a[0], b[0])
        y0 = max(a[1], b[1])
        x1 = min(a[2], b[2])
        y1 = min(a[3], b[3])
        iw = max(0.0, x1 - x0)
        ih = max(0.0, y1 - y0)
        inter = iw * ih
        ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] -
                                                              b[1]) - inter
        return inter / ua if ua > 0 else 0.0

    merged: List[List[float]] = []
    for b in list(vlm_boxes_norm) + list(tool_boxes_norm):
        if all(iou(b, m) < iou_dedup for m in merged):
            merged.append([float(x) for x in b])
    return merged


# --------------------------------------------------------------------------- #
# Step 4 (deterministic mode): run the three novel tools and collect boxes
# --------------------------------------------------------------------------- #
@dataclass
class ToolVerdict:
    label: str = "authentic"
    score: float = 0.5
    boxes_norm: List[List[float]] = field(default_factory=list)
    detail: Dict[str, Any] = field(default_factory=dict)


def run_tools_deterministic(image_path: str,
                            regions: List[Dict[str, Any]]) -> ToolVerdict:
    """CPU-only forensic decision: the 3 novel tools on the proposed regions.

    - Guilloche-Flow Consistency: Gabor/FFT band anomaly -> broken-region boxes.
    - CrossFieldChecksumInference: ICAO check digits of a complete MRZ read by
      OCR (needs an OCR back-end that returns text, e.g. EasyOCR).
    - TemplateCoherence: Mahalanobis distance of each region's geometry to the
      fitted per-template prior (needs the prior JSON, see
      bmvc_v4/tools/template_coherence.py; skipped when it is absent).
    Any tool that flags a region contributes its bbox to the grounding output.
    detail["tools_run"], detail["tools_skipped"] and detail["tool_errors"]
    record what actually executed.
    """
    import cv2
    from bmvc_v4.tool_agent import registry as reg_mod

    boxes: List[List[float]] = []
    violations = 0
    detail: Dict[str, Any] = {
        "tools_run": [],
        "tools_skipped": {},
        "tool_errors": {}
    }
    if not regions:
        detail["tools_skipped"]["all"] = "no candidate regions"
        return ToolVerdict(label="authentic", score=0.1, detail=detail)

    # --- Guilloche-Flow: broken-background components become boxes ----------
    try:
        gfc = reg_mod._get_guilloche()
        img = cv2.imread(image_path)
        if img is None:
            raise FileNotFoundError(image_path)
        reports = gfc.rank(img, [r["bbox_norm"] for r in regions])
        for r in reports:
            if float(r.flow_score) < 0.5:  # broken region
                boxes.append([float(x) for x in r.bbox_norm])
                violations += 1
        detail["guilloche_min"] = min((float(r.flow_score) for r in reports),
                                      default=1.0)
        detail["tools_run"].append("guilloche_flow_consistency")
    except Exception as e:  # tool abstains
        detail["tool_errors"]["guilloche_flow_consistency"] = repr(e)

    # --- CrossFieldChecksum: MRZ check digits ------------------------------
    fields, mrz_box = _mrz_fields(regions)
    if not fields:
        detail["tools_skipped"]["cross_field_checksum_inference"] = (
            "no complete MRZ found by OCR")
    else:
        try:
            from bmvc_v4.tools.doc_consistency import \
                cross_field_checksum_inference
            cf = cross_field_checksum_inference(fields)
            if cf.get("implicated_fields"):
                boxes.append([float(x) for x in mrz_box])
                violations += 1
            detail["cross_field"] = cf.get("summary", {})
            detail["tools_run"].append("cross_field_checksum_inference")
        except Exception as e:
            detail["tool_errors"]["cross_field_checksum_inference"] = repr(e)

    # --- TemplateCoherence: per-field geometry prior ------------------------
    prior = reg_mod.template_prior_path()
    if not os.path.isfile(prior):
        detail["tools_skipped"]["template_coherence"] = (
            f"prior not found: {prior}")
    else:
        try:
            tc = reg_mod._get_template_coherence(prior)
            for r in regions:
                res = tc.score(image_path, r["bbox_norm"], r.get("slot_type"))
                if float(res.get("mahalanobis", 0.0)) > tc_threshold():
                    boxes.append([float(x) for x in r["bbox_norm"]])
                    violations += 1
            detail["tools_run"].append("template_coherence")
        except Exception as e:
            detail["tool_errors"]["template_coherence"] = repr(e)

    label = "manipulated" if violations > 0 else "authentic"
    score = min(0.99, 0.5 + 0.1 * violations) if violations else 0.1
    return ToolVerdict(label=label,
                       score=score,
                       boxes_norm=boxes,
                       detail=detail)


def tc_threshold() -> float:
    return float(os.environ.get("TAMPERLENS_TC_THRESH", "3.0"))


# --------------------------------------------------------------------------- #
# Step 4 (vlm mode): agent loop — defined in run_tamperlens.py where the model
# is loaded, to keep this module importable without torch/transformers.
# --------------------------------------------------------------------------- #
