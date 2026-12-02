#!/bin/bash
# Headline model: full fine-tune of Qwen3-VL-8B-Instruct on the joint
# OSTF + FantasyID chain-of-thought SFT data (datasets ostf_cot, fantasyid_cot).
#
# Needs the qwen-vl-finetune training framework (qwenvl/ package and
# scripts/zero3.json), which is not part of this repository; see
# qwen-vl-finetune/README.md for how to obtain it and register the datasets.
set -euo pipefail

# ---- settings (override from the environment) -----------------------------
REPO_ROOT="$(cd "$(dirname "$0")" && pwd)"
QWENVL_DIR="${QWENVL_DIR:-${REPO_ROOT}/qwen-vl-finetune}"   # contains qwenvl/ and scripts/zero3.json
BACKBONE="${TAMPERLENS_BACKBONE:-Qwen/Qwen3-VL-8B-Instruct}"
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/outputs/headline_qwen3vl}"
DATASETS="${DATASETS:-ostf_cot,fantasyid_cot}"
GPUS="${GPUS:-0,1,2,3,4,5,6,7}"            # comma-separated GPU ids
MASTER_PORT="${MASTER_PORT:-29580}"
TORCHRUN="${TORCHRUN:-torchrun}"

ENTRY="${QWENVL_DIR}/qwenvl/train/train_qwen.py"
DEEPSPEED_CFG="${QWENVL_DIR}/scripts/zero3.json"
for f in "${ENTRY}" "${DEEPSPEED_CFG}"; do
  if [ ! -f "${f}" ]; then
    echo "Missing ${f}. Set QWENVL_DIR to a qwen-vl-finetune checkout (see qwen-vl-finetune/README.md)." >&2
    exit 1
  fi
done

export NCCL_IB_TIMEOUT=50
export NCCL_TIMEOUT=3600000
export OMP_NUM_THREADS=2
export CUDA_VISIBLE_DEVICES="${GPUS}"
export PYTHONPATH="${QWENVL_DIR}:${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
N_GPUS=$(echo "${GPUS}" | tr ',' '\n' | wc -l | tr -d ' ')

echo "Backbone : ${BACKBONE}"
echo "Datasets : ${DATASETS}"
echo "GPUs     : ${GPUS} (${N_GPUS})"
echo "Output   : ${OUTPUT_DIR}"
echo "Started  : $(date)"

cd "${QWENVL_DIR}"
"${TORCHRUN}" --nnodes=1 --node_rank=0 --nproc_per_node="${N_GPUS}" \
  --master_addr=127.0.0.1 --master_port="${MASTER_PORT}" \
  "${ENTRY}" \
  --deepspeed "${DEEPSPEED_CFG}" \
  --model_name_or_path "${BACKBONE}" \
  --dataset_use "${DATASETS}" \
  --data_flatten True --tune_mm_vision False --tune_mm_mlp True --tune_mm_llm True --bf16 \
  --output_dir "${OUTPUT_DIR}" \
  --num_train_epochs 3 --per_device_train_batch_size 1 --per_device_eval_batch_size 2 \
  --gradient_accumulation_steps 4 --max_pixels 200704 --min_pixels 784 \
  --eval_strategy no --save_strategy steps --save_steps 50 --save_total_limit 3 \
  --learning_rate 1e-5 --weight_decay 0.05 --warmup_ratio 0.1 --max_grad_norm 1 \
  --lr_scheduler_type cosine --logging_steps 5 --model_max_length 8192 \
  --gradient_checkpointing True --dataloader_num_workers 2 \
  --run_name headline_qwen3vl --report_to none

echo "Finished: $(date)"
