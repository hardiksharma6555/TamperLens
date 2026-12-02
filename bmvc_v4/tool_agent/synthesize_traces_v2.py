"""ForensicCoT v4 - SFT trace synthesiser using the 3 NOVEL tools.

The canonical_train.jsonl written by
bmvc_v4/fair_bench/build_canonical_split.py only carries:

    image_id, image_path, image_hw, domain {fid|ostf}, method, label,
    gt_boxes_norm, gt_field_names

So we synthesise tool *results* from this minimal GT (no real model
calls, no GPU) so that the SFT mixture trains the policy to **call the
right tools and cite their outputs** -- not to learn the tools'
internals (which are deterministic at inference time).

The 3 novel tools we explicitly exercise:

    T_CFCI  - CrossFieldChecksumInference  (doc_consistency.cross_field_checksum_inference)
    T_GFC   - GuillocheFlowConsistency     (guilloche_flow.GuillocheFlowConsistency.score_region)
    T_TC    - TemplateCoherence            (template_coherence.TemplateCoherence.score)

Trace shape per sample (Qwen-VL chat template):

    user      :  <image>  + question
    assistant :  <tool_call>{name, args, id}</tool_call>     (xN)
    tool      :  <tool_result id=cN>{...}</tool_result>      (xN)
    assistant :  <final>{verdict, regions:[{bbox, evidence:"[T#n] Tool.method"}...]}</final>

Run:
    python -m bmvc_v4.tool_agent.synthesize_traces_v2 \
        --canonical data/splits/canonical_train.jsonl \
        --out outputs/agent_traces/agent_traces_train.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import random
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Novel-tool descriptors. Names match the tool classes / functions on disk.
# ---------------------------------------------------------------------------
TOOL_CFCI = ("CrossFieldChecksumInference", "cross_field_checksum_inference")
TOOL_GFC = ("GuillocheFlowConsistency", "score_region")
TOOL_TC = ("TemplateCoherence", "score")
TOOL_OCR = ("OCR", "extract_fields")
TOOL_FACE = ("FaceDetect", "detect")
TOOL_ARCFACE = ("ArcFaceCompare", "compare")
TOOL_DINO = ("DINOv3SuspicionRank", "rank")

# FID method --> which novel tool(s) the failing rule should implicate.
# The OSTF set is text-only scene tampering, no document layout/security,
# so we still call TC + DINO but never the guilloche tool.
FID_METHOD_TO_RULE: Dict[str, str] = {
    "face_text": "face_and_text",
    # any future named method falls through to "generic"
}

# Field naming convention used in the evidence cite strings.
FIELD_GUESSES = [
    "name", "dob", "id_number", "photo", "issue_date", "expiry_date",
    "signature", "address"
]


# ---------------------------------------------------------------------------
# Synthetic tool-result builders. Each returns a JSON-serialisable dict.
# ---------------------------------------------------------------------------
def _result_ocr(regions: List[List[float]], is_attack: bool,
                method: str) -> Dict[str, Any]:
    """Pretend OCR extracted text fields. For face_text attacks we mark the
    textual region(s) as having low-confidence chars (will be flagged later
    by CFCI). For pristine cards everything reads clean."""
    fields = []
    for i, bb in enumerate(regions[:4]):
        fname = FIELD_GUESSES[i % len(FIELD_GUESSES)]
        conf = round(random.uniform(0.55, 0.78), 3) if is_attack else round(
            random.uniform(0.88, 0.99), 3)
        fields.append({
            "field": fname,
            "bbox": bb,
            "text": f"<{fname.upper()}_VAL>",
            "conf": conf
        })
    return {"fields": fields, "lang": "und"}


def _result_face_detect(regions: List[List[float]]) -> Dict[str, Any]:
    # pick the first reasonably square bbox as the face
    face = regions[0] if regions else [0.3, 0.3, 0.5, 0.6]
    return {"faces": [{"bbox": face, "conf": 0.97}]}


def _result_arcface(face_bbox: List[float], is_attack: bool) -> Dict[str, Any]:
    sim = round(random.uniform(0.18, 0.42), 3) if is_attack else round(
        random.uniform(0.78, 0.93), 3)
    return {
        "self_similarity": sim,
        "match": bool(sim > 0.5),
        "face_bbox": face_bbox
    }


def _result_cfci(regions: List[List[float]],
                 is_attack: bool) -> Dict[str, Any]:
    """CrossFieldChecksumInference output. If attack, mark one field as
    failing its checksum and return it as implicated."""
    if is_attack and regions:
        impl_idx = random.randrange(min(2, len(regions)))
        impl_bbox = regions[impl_idx]
        fname = FIELD_GUESSES[impl_idx]
        return {
            "implicated_fields": [{
                "field": fname,
                "bbox": impl_bbox,
                "reason": "checksum_mismatch",
                "expected_check": "X",
                "found_check": "?",
            }],
            "all_pass":
            False,
        }
    return {"implicated_fields": [], "all_pass": True}


def _result_gfc(regions: List[List[float]], is_attack: bool) -> Dict[str, Any]:
    """GuillocheFlowConsistency: low flow_score = suspicious."""
    out = []
    for i, bb in enumerate(regions[:3]):
        if is_attack and i == 0:
            score = round(random.uniform(0.05, 0.22), 3)
        else:
            score = round(random.uniform(0.62, 0.91), 3)
        out.append({"bbox": bb, "flow_score": score, "card_band_ref": 0.78})
    return {"per_region": out, "threshold": 0.40}


def _result_tc(regions: List[List[float]], is_attack: bool) -> Dict[str, Any]:
    """TemplateCoherence Mahalanobis distance per region/field."""
    out = []
    for i, bb in enumerate(regions[:4]):
        if is_attack and i < 2:
            mah = round(random.uniform(8.5, 18.0), 2)
            flag = True
        else:
            mah = round(random.uniform(0.6, 3.5), 2)
            flag = False
        out.append({
            "bbox": bb,
            "field_type": FIELD_GUESSES[i % len(FIELD_GUESSES)],
            "mahalanobis": mah,
            "anomalous": flag,
        })
    return {"per_region": out, "threshold": 6.0}


def _result_dino(regions: List[List[float]],
                 is_attack: bool) -> Dict[str, Any]:
    ranked = []
    for i, bb in enumerate(regions[:4]):
        s = round(random.uniform(0.55, 0.92), 3) if is_attack else round(
            random.uniform(0.05, 0.30), 3)
        ranked.append({"bbox": bb, "suspicion": s})
    ranked.sort(key=lambda x: -x["suspicion"])
    return {"ranked_regions": ranked}


# ---------------------------------------------------------------------------
# Per-sample tool plan
# ---------------------------------------------------------------------------
def plan_tools(sample: Dict[str, Any]) -> List[Tuple[str, str]]:
    """Return ordered list of (ToolName, method_id) to call."""
    domain = sample["domain"]
    method = sample.get("method", "none")
    label = sample["label"]

    plan: List[Tuple[str, str]] = []
    # 1. cheap discovery
    plan.append(TOOL_OCR)

    if domain == "fid":
        # face/text fid: face pipeline + the 3 novel tools.
        # We rotate which novel tool is dropped (>5 plan cap) so each one is
        # exercised in a meaningful fraction of FID-attack traces.
        plan.append(TOOL_FACE)
        if label == "manipulated":
            plan.append(TOOL_ARCFACE)
        novel = [TOOL_TC, TOOL_GFC, TOOL_CFCI]
        random.shuffle(novel)
        plan.extend(novel)
    else:
        # OSTF: scene text tampering. No guilloche, no MRZ; still TC+DINO.
        plan.append(TOOL_TC)
        plan.append(TOOL_DINO)
        if label == "manipulated":
            # half the time also try CFCI in case scene text happens to be IDish
            if random.random() < 0.5:
                plan.append(TOOL_CFCI)

    # cap at 5 to keep traces small
    if len(plan) > 5:
        plan = plan[:5]
    return plan


# ---------------------------------------------------------------------------
# Result dispatch
# ---------------------------------------------------------------------------
def call_tool(tool: Tuple[str, str], sample: Dict[str, Any],
              face_bbox: Optional[List[float]]) -> Dict[str, Any]:
    name, _ = tool
    is_attack = sample["label"] == "manipulated"
    regions = sample.get("gt_boxes_norm") or []
    if name == "OCR":
        return _result_ocr(regions, is_attack, sample.get("method", ""))
    if name == "FaceDetect":
        return _result_face_detect(regions)
    if name == "ArcFaceCompare":
        return _result_arcface(face_bbox or [0.3, 0.3, 0.5, 0.6], is_attack)
    if name == "CrossFieldChecksumInference":
        return _result_cfci(regions, is_attack)
    if name == "GuillocheFlowConsistency":
        return _result_gfc(regions, is_attack)
    if name == "TemplateCoherence":
        return _result_tc(regions, is_attack)
    if name == "DINOv3SuspicionRank":
        return _result_dino(regions, is_attack)
    return {"warning": f"unknown tool {name}"}


def tool_args(tool: Tuple[str, str], sample: Dict[str, Any],
              ocr_fields: Optional[List[Dict[str, Any]]]) -> Dict[str, Any]:
    name, _ = tool
    img = sample["image_path"]
    regions = sample.get("gt_boxes_norm") or []
    if name == "OCR":
        return {"image_path": img}
    if name == "FaceDetect":
        return {"image_path": img}
    if name == "ArcFaceCompare":
        return {"image_path": img, "ref": "card_template"}
    if name == "CrossFieldChecksumInference":
        # build {mrz_line, aadhaar, pan} stubs from OCR
        fields = {}
        if ocr_fields:
            for f in ocr_fields[:3]:
                fields[f["field"]] = f.get("text", "")
        if not fields:
            fields = {
                "mrz_line": "P<UTOERIKSSON<<...",
                "aadhaar": "",
                "pan": ""
            }
        return {"fields": fields}
    if name == "GuillocheFlowConsistency":
        return {"image_path": img, "regions": regions[:3]}
    if name == "TemplateCoherence":
        return {
            "image_path":
            img,
            "regions": [{
                "bbox": bb,
                "field_type": FIELD_GUESSES[i % len(FIELD_GUESSES)]
            } for i, bb in enumerate(regions[:4])]
        }
    if name == "DINOv3SuspicionRank":
        return {"image_path": img}
    return {"image_path": img}


# ---------------------------------------------------------------------------
# Build the multi-turn trace + final verdict with citations
# ---------------------------------------------------------------------------
QUESTION = (
    "You are a document-forensics agent. Examine the attached image. "
    "Decide if it is a bona-fide identity document / pristine scene-text "
    "image, or a manipulated one. If manipulated, return the suspect "
    "regions as normalized xyxy boxes and cite the tool(s) whose output "
    "implicated each region. Use the tools as needed.")


def _evidence_from_results(plan: List[Tuple[str, str]],
                           results: List[Dict[str, Any]],
                           regions: List[List[float]]) -> List[Dict[str, Any]]:
    """Walk through tool results, attribute each implicated region to the
    earliest tool that flagged it. Return final region list with cites."""
    cites: Dict[Tuple[float, ...], str] = {}
    for idx, (tool, res) in enumerate(zip(plan, results), start=1):
        name, method = tool
        cite = f"[T#{idx}] {name}.{method}"
        if name == "CrossFieldChecksumInference":
            for impl in res.get("implicated_fields", []):
                bb = tuple(impl["bbox"])
                cites.setdefault(bb, cite)
        elif name == "GuillocheFlowConsistency":
            thr = res.get("threshold", 0.40)
            for r in res.get("per_region", []):
                if r["flow_score"] < thr:
                    cites.setdefault(tuple(r["bbox"]), cite)
        elif name == "TemplateCoherence":
            thr = res.get("threshold", 6.0)
            for r in res.get("per_region", []):
                if r.get("anomalous") or r["mahalanobis"] > thr:
                    cites.setdefault(tuple(r["bbox"]), cite)
        elif name == "ArcFaceCompare":
            if not res.get("match", True):
                cites.setdefault(tuple(res["face_bbox"]), cite)
        elif name == "DINOv3SuspicionRank":
            for r in res.get("ranked_regions", [])[:1]:
                if r["suspicion"] > 0.5:
                    cites.setdefault(tuple(r["bbox"]), cite)

    out = []
    # preserve GT region ordering
    for bb in regions:
        key = tuple(bb)
        if key in cites:
            out.append({"bbox": list(bb), "evidence": cites[key]})
    # if attack but no cites (shouldn't happen), fall back to first region
    if not out and regions:
        out.append({
            "bbox": list(regions[0]),
            "evidence": f"[T#{len(plan)}] {plan[-1][0]}.{plan[-1][1]}"
        })
    return out


def build_trace(sample: Dict[str, Any]) -> Dict[str, Any]:
    plan = plan_tools(sample)
    regions = sample.get("gt_boxes_norm") or []
    is_attack = sample["label"] == "manipulated"

    messages: List[Dict[str, Any]] = [{
        "role":
        "user",
        "content": [{
            "type": "image",
            "image": sample["image_path"]
        }, {
            "type": "text",
            "text": QUESTION
        }]
    }]

    results: List[Dict[str, Any]] = []
    ocr_fields: Optional[List[Dict[str, Any]]] = None
    face_bbox: Optional[List[float]] = None

    for idx, tool in enumerate(plan, start=1):
        args = tool_args(tool, sample, ocr_fields)
        cid = f"c{idx}"
        call_blob = {"name": tool[0], "arguments": args, "id": cid}
        messages.append({
            "role":
            "assistant",
            "content":
            f"<tool_call>{json.dumps(call_blob)}</tool_call>"
        })
        res = call_tool(tool, sample, face_bbox)
        results.append(res)
        if tool[0] == "OCR":
            ocr_fields = res.get("fields")
        elif tool[0] == "FaceDetect" and res.get("faces"):
            face_bbox = res["faces"][0]["bbox"]
        messages.append({
            "role":
            "tool",
            "tool_call_id":
            cid,
            "name":
            tool[0],
            "content":
            f"<tool_result id=\"{cid}\">{json.dumps(res)}</tool_result>"
        })

    if is_attack:
        evidence_regions = _evidence_from_results(plan, results, regions)
        final = {"verdict": "manipulated", "regions": evidence_regions}
    else:
        final = {"verdict": "pristine", "regions": []}

    messages.append({
        "role": "assistant",
        "content": f"<final>{json.dumps(final)}</final>"
    })

    return {
        "id": sample["image_id"],
        "domain": sample["domain"],
        "method": sample.get("method"),
        "label": sample["label"],
        "n_tool_calls": len(plan),
        "tools_called": [t[0] for t in plan],
        "messages": messages,
        "verdict": final,
    }


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def iter_jsonl(path: Path):
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def main():
    ap = argparse.ArgumentParser()
    data = os.environ.get("TAMPERLENS_DATA", "data")
    ap.add_argument("--canonical",
                    default=os.path.join(data, "splits", "canonical_train.jsonl"))
    ap.add_argument("--out",
                    default=os.path.join("outputs", "agent_traces",
                                         "agent_traces_train.jsonl"))
    ap.add_argument("--report",
                    default=os.path.join("outputs", "agent_traces",
                                         "traces_report.md"))
    ap.add_argument("--seed", type=int, default=20260525)
    args = ap.parse_args()

    random.seed(args.seed)

    canon = Path(args.canonical)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    n = 0
    call_count_hist = Counter()
    novel_tool_hits = Counter()
    by_domain_label = Counter()
    fid_attack_n = 0
    fid_attack_novel = Counter()
    skipped = 0

    seen_ids = set()
    with out.open("w") as fout:
        for sample in iter_jsonl(canon):
            # dedupe (canonical file has duplicates)
            if sample["image_id"] in seen_ids:
                continue
            seen_ids.add(sample["image_id"])
            try:
                trace = build_trace(sample)
            except Exception as e:
                skipped += 1
                continue
            fout.write(json.dumps(trace) + "\n")
            n += 1
            call_count_hist[trace["n_tool_calls"]] += 1
            tools = set(trace["tools_called"])
            by_domain_label[(sample["domain"], sample["label"])] += 1
            for t in ("CrossFieldChecksumInference",
                      "GuillocheFlowConsistency", "TemplateCoherence"):
                if t in tools:
                    novel_tool_hits[t] += 1
            if sample["domain"] == "fid" and sample["label"] == "manipulated":
                fid_attack_n += 1
                for t in ("CrossFieldChecksumInference",
                          "GuillocheFlowConsistency", "TemplateCoherence"):
                    if t in tools:
                        fid_attack_novel[t] += 1

    # ---- report ----
    lines = []
    lines.append("# Agent Trace Synthesis Report\n")
    lines.append(f"Source canonical file: `{canon}`")
    lines.append(f"Output traces: `{out}`")
    lines.append(f"Generated: {n} unique traces ({skipped} skipped)\n")
    lines.append("## Domain x label distribution")
    for k, v in sorted(by_domain_label.items()):
        lines.append(f"- {k[0]}/{k[1]}: {v}")
    lines.append("\n## Tool-call count per trace")
    for k in sorted(call_count_hist):
        lines.append(f"- {k} calls: {call_count_hist[k]}")
    lines.append("\n## Novel-tool coverage (all traces)")
    for t in ("CrossFieldChecksumInference", "GuillocheFlowConsistency",
              "TemplateCoherence"):
        pct = 100.0 * novel_tool_hits[t] / max(n, 1)
        lines.append(f"- {t}: {novel_tool_hits[t]} ({pct:.1f}%)")
    lines.append("\n## Novel-tool coverage on FID **attack** subset"
                 f" (N={fid_attack_n})")
    for t in ("CrossFieldChecksumInference", "GuillocheFlowConsistency",
              "TemplateCoherence"):
        pct = 100.0 * fid_attack_novel[t] / max(fid_attack_n, 1)
        lines.append(f"- {t}: {fid_attack_novel[t]} ({pct:.1f}%)")
    lines.append(
        "\n## Caveats\n"
        "- Tool *results* are synthesised from GT (not real OCR/CV outputs); "
        "this is intentional for SFT - we are teaching the policy to "
        "call the right tools and cite the right outputs, not to "
        "re-implement the tools.\n"
        "- OSTF samples never call GuillocheFlowConsistency (no security "
        "background) and only sometimes call CFCI.\n"
        "- Attack regions for which no tool's heuristic fires (rare) fall "
        "back to citing the last tool in the plan so every region carries "
        "an evidence tag.\n"
        "- FID `method` is uniformly `face_text` in the canonical file, so "
        "the plan does not branch on sub-method; downstream we can extend "
        "`plan_tools` if a finer GT becomes available.")

    Path(args.report).write_text("\n".join(lines) + "\n")
    print(f"wrote {n} traces -> {out}")
    print(f"report -> {args.report}")


if __name__ == "__main__":
    main()
