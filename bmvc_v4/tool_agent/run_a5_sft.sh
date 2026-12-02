#!/bin/bash
# A5 tool-agent SFT: FSDP fine-tune of a fresh LoRA on top of
# (Qwen3-VL-8B + stage-1 LoRA merged), using multi-turn tool-call traces
# from bmvc_v4/tool_agent/synthesize_traces_v2.py.
# Only assistant turns are supervised (labels masked elsewhere to -100).
#
# effective batch = N_GPUS * per_gpu_batch(1) * grad_accum(2)
set -euo pipefail

# ---- settings (override from the environment) -----------------------------
REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
MODEL="${TAMPERLENS_BACKBONE:-Qwen/Qwen3-VL-8B-Instruct}"
V2_ADAPTER="${V2_ADAPTER:-}"         # required: stage-1 LoRA adapter directory
DATA="${DATA:-${REPO_ROOT}/outputs/agent_traces/agent_traces_train.jsonl}"
SYS_PROMPT="${SYS_PROMPT:-}"         # optional text file with a system prompt
OUT="${OUT:-${REPO_ROOT}/outputs/a5_sft}"
GPUS="${GPUS:-0,1}"
TORCHRUN="${TORCHRUN:-torchrun}"

if [ -z "${V2_ADAPTER}" ]; then
  echo "Set V2_ADAPTER to the stage-1 LoRA adapter directory." >&2
  exit 1
fi

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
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
  bmvc_v4/tool_agent/train_a5_sft.py \
  --model_path         "${MODEL}" \
  --v2_adapter         "${V2_ADAPTER}" \
  --data_path          "${DATA}" \
  --output_dir         "${OUT}" \
  --system_prompt_path "${SYS_PROMPT}" \
  --num_epochs         3 \
  --lr                 1e-5 \
  --grad_accum         2 \
  --lora_r             64 \
  --lora_alpha         128 \
  --lora_dropout       0.05 \
  --max_pixels         200704 \
  --max_length         12288 \
  --warmup_ratio       0.03 \
  --weight_decay       0.05 \
  --save_steps         300 \
  --logging_steps      20 \
  2>&1 | tee -a "${LOG}"
