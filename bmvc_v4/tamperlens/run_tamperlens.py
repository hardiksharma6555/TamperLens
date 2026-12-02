"""TamperLens driver: runs the Algorithm-1 pipeline over a test manifest and
writes unified prediction records for bmvc_v4/fair_bench/eval_unified.py.

Manifest: one JSON object per line with at least "image_id" and an image path
("image_path", "path" or "abs_path"). Relative paths are resolved against
--data-root (default: $TAMPERLENS_DATA or ./data). The canonical test manifest
is written by bmvc_v4/fair_bench/build_canonical_split.py.

Deterministic mode (CPU, no VLM):
    python -m bmvc_v4.tamperlens.run_tamperlens \
        --manifest data/splits/canonical_test.jsonl \
        --domain fid --mode deterministic \
        --out outputs/preds_tamperlens_det.jsonl

VLM agent loop (GPU):
    python -m bmvc_v4.tamperlens.run_tamperlens \
        --manifest data/splits/canonical_test.jsonl \
        --mode vlm --backbone Qwen/Qwen3-VL-8B-Instruct \
        --adapter /path/to/trained/lora_adapter \
        --out outputs/preds_tamperlens_vlm.jsonl

Then score:
    python bmvc_v4/fair_bench/eval_unified.py \
        --preds outputs/preds_tamperlens_det.jsonl \
        --gt data/splits/canonical_test.jsonl \
        --out outputs/metrics_tamperlens_det.json

Every output record carries "status" ("ok" or "error"), "n_regions",
"tools_run", "tools_skipped" and "tool_errors" so that failed images can be told apart from
genuine "pristine" predictions.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from pathlib import Path

REPO = str(Path(__file__).resolve().parents[2])
if REPO not in sys.path:
    sys.path.insert(0, REPO)

DEFAULT_BACKBONE = "Qwen/Qwen3-VL-8B-Instruct"

from bmvc_v4.tamperlens import pipeline as P
from bmvc_v4.tamperlens.system_prompt import SYSTEM_PROMPT


def image_path_for(rec: dict, data_root: str = "") -> str:
    """Resolve the on-disk path for a manifest record."""
    p = ""
    for k in ("image_path", "path", "abs_path"):
        if rec.get(k):
            p = rec[k]
            break
    if not p:
        p = rec.get("image_id", "")
    if p and not os.path.isabs(p) and data_root:
        cand = os.path.join(data_root, p)
        if os.path.exists(cand) or not os.path.exists(p):
            return cand
    return p


# --------------------------------------------------------------------------- #
# VLM agent loop (Step 4, vlm mode). Imported lazily so deterministic mode
# never needs torch/transformers.
# --------------------------------------------------------------------------- #
def load_vlm(backbone: str, adapter: str):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    proc = AutoProcessor.from_pretrained(backbone, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        backbone,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return model, proc


def run_agent_loop(model,
                   proc,
                   image_path,
                   evidence_text,
                   registry,
                   max_turns=4,
                   max_new_tokens=1024):
    """Multi-turn tool loop: generate -> dispatch tool -> append -> until <answer>.

    Returns raw model text (parsed downstream by rewards/parser.parse_response).
    Tool dispatch is wired through bmvc_v4.tool_agent.registry. This is the
    GPU path; see run_tamperlens.sh.
    """
    import asyncio
    import torch
    from PIL import Image

    user = evidence_text + "\n\nAnalyse the image."
    chat = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT
        },
        {
            "role":
            "user",
            "content": [
                {
                    "type": "image",
                    "image": Image.open(image_path).convert("RGB")
                },
                {
                    "type": "text",
                    "text": user
                },
            ]
        },
    ]
    text_acc = ""
    for _turn in range(max_turns):
        prompt = proc.apply_chat_template(chat,
                                          tokenize=False,
                                          add_generation_prompt=True)
        inputs = proc(text=[prompt],
                      images=[Image.open(image_path).convert("RGB")],
                      return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs,
                                 max_new_tokens=max_new_tokens,
                                 do_sample=False)
        seg = proc.tokenizer.decode(out[0, inputs["input_ids"].shape[1]:],
                                    skip_special_tokens=False)
        text_acc += seg
        if "<tool_call>" in seg and "</tool_call>" in seg and "<answer>" not in seg:
            call = seg.split("<tool_call>")[1].split("</tool_call>")[0]
            try:
                spec = json.loads(call)
                res = asyncio.run(
                    registry.dispatch(spec["name"], spec.get("arguments", {})))
            except Exception as e:
                res = {"error": str(e)}
            chat.append({"role": "assistant", "content": seg})
            chat.append({
                "role":
                "user",
                "content":
                f"<tool_result>{json.dumps(res)}</tool_result>"
            })
            continue
        break
    return text_acc


def main():
    ap = argparse.ArgumentParser(
        description="Run the TamperLens pipeline over a manifest.")
    ap.add_argument("--manifest", required=True,
                    help="JSONL manifest (e.g. data/splits/canonical_test.jsonl)")
    ap.add_argument("--out", default=None,
                    help="output JSONL (default: outputs/preds_tamperlens_<mode>.jsonl)")
    ap.add_argument("--mode",
                    choices=["deterministic", "vlm"],
                    default="deterministic")
    ap.add_argument("--domain",
                    default=None,
                    help="filter manifest to this domain (e.g. fid, ostf)")
    ap.add_argument("--data-root",
                    default=os.environ.get("TAMPERLENS_DATA", "data"),
                    help="root for relative image paths (env TAMPERLENS_DATA)")
    ap.add_argument("--backbone",
                    default=os.environ.get("TAMPERLENS_BACKBONE",
                                           DEFAULT_BACKBONE),
                    help="HF id or local path of the backbone (env TAMPERLENS_BACKBONE)")
    ap.add_argument("--adapter",
                    default=os.environ.get("TAMPERLENS_ADAPTER", ""),
                    help="trained LoRA adapter directory; required for --mode vlm "
                    "(env TAMPERLENS_ADAPTER)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument(
        "--fuse-tools",
        action="store_true",
        help="vlm mode: also fuse deterministic tool boxes into grounding")
    args = ap.parse_args()

    if args.mode == "vlm" and not args.adapter:
        ap.error("--mode vlm needs --adapter (or TAMPERLENS_ADAPTER)")
    out_path = args.out or os.path.join("outputs",
                                        f"preds_tamperlens_{args.mode}.jsonl")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)

    rows = [json.loads(l) for l in open(args.manifest) if l.strip()]
    if args.domain:
        rows = [r for r in rows if r.get("domain") == args.domain]
    if args.limit:
        rows = rows[:args.limit]

    model = proc = registry = None
    if args.mode == "vlm":
        from bmvc_v4.tool_agent.registry import build_default_registry
        registry = build_default_registry()
        model, proc = load_vlm(args.backbone, args.adapter)

    from ForensicCoT_v2.rewards.parser import parse_response

    n = n_err = 0
    with open(out_path, "w") as fp:
        for rec in rows:
            iid = rec["image_id"]
            ipath = image_path_for(rec, args.data_root)
            status, err = "ok", None
            tools_run, tool_errors, tools_skipped, n_regions = [], {}, {}, 0
            proposer = {}
            try:
                regions = P.propose_regions(ipath)
                proposer = P.last_proposer_meta()
                n_regions = len(regions)
                evidence_text, regions = P.build_evidence_pack(regions)

                if args.mode == "deterministic":
                    tv = P.run_tools_deterministic(ipath, regions)
                    label, score = tv.label, tv.score
                    boxes = tv.boxes_norm
                    tools_run = tv.detail.get("tools_run", [])
                    tool_errors = tv.detail.get("tool_errors", {})
                    tools_skipped = tv.detail.get("tools_skipped", {})
                else:
                    raw = run_agent_loop(model, proc, ipath, evidence_text,
                                         registry)
                    parsed = parse_response(raw)
                    label = ("manipulated" if parsed["label"] == "manipulated"
                             else "pristine")
                    score = 0.9 if label == "manipulated" else 0.1
                    boxes = [[
                        b[0] / 1000, b[1] / 1000, b[2] / 1000, b[3] / 1000
                    ] for b in parsed["boxes"]]
                    tools_run = ["vlm"]
                    if args.fuse_tools:
                        tv = P.run_tools_deterministic(ipath, regions)
                        boxes = P.fuse_grounding(boxes, tv.boxes_norm)
                        tools_run += tv.detail.get("tools_run", [])
                        tool_errors = tv.detail.get("tool_errors", {})
                        tools_skipped = tv.detail.get("tools_skipped", {})
            except Exception as e:
                label, score, boxes = "pristine", 0.0, []
                status, err = "error", repr(e)
                n_err += 1
                sys.stderr.write(f"ERR {iid}: {e}\n")
                traceback.print_exc(file=sys.stderr)

            fp.write(
                json.dumps(
                    {
                        "image_id": iid,
                        "label": "manipulated" if label ==
                        "manipulated" else "pristine",
                        "score": float(score),
                        "boxes": [[float(x) for x in b] for b in boxes],
                        "box_scores": [float(score)] * len(boxes),
                        "mask": None,
                        "status": status,
                        "error": err,
                        "n_regions": n_regions,
                        "tools_run": tools_run,
                        "tool_errors": tool_errors,
                        "tools_skipped": tools_skipped,
                        "proposer": proposer,
                    }) + "\n")
            n += 1
            if n % 100 == 0:
                print(f"[tamperlens] {n}/{len(rows)}", flush=True)
    print(f"[tamperlens] wrote {n} predictions ({n_err} errors) -> {out_path}")


if __name__ == "__main__":
    main()
