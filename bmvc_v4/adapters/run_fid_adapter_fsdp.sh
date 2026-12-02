#!/bin/bash
# FantasyID-only LoRA adapter, FSDP version: loads the stage-1 LoRA, merges
# it, attaches a fresh LoRA and fine-tunes on FantasyID localisation SFT data
# (JSONL with "image" and chat "messages"; see FIDSFTDataset in
# train_fid_adapter_fsdp.py for the expected schema).
#
# effective batch = N_GPUS * per_gpu_batch(1) * grad_accum(4)
set -euo pipefail

# ---- settings (override from the environment) -----------------------------
REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
MODEL="${TAMPERLENS_BACKBONE:-Qwen/Qwen3-VL-8B-Instruct}"
V2_ADAPTER="${V2_ADAPTER:-}"         # required: stage-1 LoRA adapter directory
DATA="${DATA:-}"                     # required: FantasyID SFT JSONL
OUT="${OUT:-${REPO_ROOT}/outputs/fid_adapter_fsdp}"
GPUS="${GPUS:-0}"
TORCHRUN="${TORCHRUN:-torchrun}"

if [ -z "${V2_ADAPTER}" ] || [ -z "${DATA}" ]; then
  echo "Set V2_ADAPTER (stage-1 LoRA directory) and DATA (SFT JSONL)." >&2
  exit 1
fi

export OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export NCCL_DEBUG=WARN
export NCCL_ASYNC_ERROR_HANDLING=1
export CUDA_VISIBLE_DEVICES="${GPUS}"
N_GPUS=$(echo "${GPUS}" | tr ',' '\n' | wc -l | tr -d ' ')

mkdir -p "${OUT}"
LOG="${OUT}/run_$(date +%Y%m%d_%H%M%S).log"
echo "model=${MODEL} v2_adapter=${V2_ADAPTER} data=${DATA} out=${OUT} gpus=${GPUS}" | tee -a "${LOG}"

cd "${REPO_ROOT}"
"${TORCHRUN}" --standalone --nproc_per_node="${N_GPUS}" \
  bmvc_v4/adapters/train_fid_adapter_fsdp.py \
  --model_path  "${MODEL}" \
  --v2_adapter  "${V2_ADAPTER}" \
  --data_path   "${DATA}" \
  --output_dir  "${OUT}" \
  --num_epochs  5 \
  --lr          1e-5 \
  --grad_accum  4 \
  --lora_r      64 \
  --lora_alpha  128 \
  --lora_dropout 0.05 \
  --max_pixels  200704 \
  --max_length  14336 \
  --warmup_ratio 0.03 \
  --weight_decay 0.05 \
  --save_steps  300 \
  --logging_steps 20 \
  2>&1 | tee -a "${LOG}"
