#!/bin/bash
# TamperLens full pipeline (VLM agent loop + tool fusion) and evaluation.
# Deterministic CPU mode does not need this script; run it directly with
#   python -m bmvc_v4.tamperlens.run_tamperlens --mode deterministic ...
set -euo pipefail

# ---- settings (override from the environment) -----------------------------
PYTHON="${PYTHON:-python}"
TAMPERLENS_BACKBONE="${TAMPERLENS_BACKBONE:-Qwen/Qwen3-VL-8B-Instruct}"
TAMPERLENS_ADAPTER="${TAMPERLENS_ADAPTER:-}"          # required: trained LoRA adapter dir
TAMPERLENS_DATA="${TAMPERLENS_DATA:-data}"
MANIFEST="${MANIFEST:-${TAMPERLENS_DATA}/splits/canonical_test.jsonl}"
OUT_DIR="${OUT_DIR:-outputs}"
GPU="${GPU:-0}"

if [ -z "${TAMPERLENS_ADAPTER}" ]; then
  echo "Set TAMPERLENS_ADAPTER to the trained adapter directory." >&2
  exit 1
fi

cd "$(dirname "$0")/../.."          # repo root
mkdir -p "${OUT_DIR}"
export CUDA_VISIBLE_DEVICES="${GPU}"
OUT="${OUT_DIR}/preds_tamperlens_vlm.jsonl"

"${PYTHON}" -m bmvc_v4.tamperlens.run_tamperlens \
    --manifest "${MANIFEST}" --mode vlm --fuse-tools \
    --data-root "${TAMPERLENS_DATA}" \
    --backbone "${TAMPERLENS_BACKBONE}" --adapter "${TAMPERLENS_ADAPTER}" \
    --out "${OUT}"

"${PYTHON}" bmvc_v4/fair_bench/eval_unified.py \
    --preds "${OUT}" --gt "${MANIFEST}" \
    --method_name tamperlens_vlm --out "${OUT_DIR}/metrics_tamperlens_vlm.json"
