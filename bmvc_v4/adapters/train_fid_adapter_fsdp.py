#!/usr/bin/env python3
"""FantasyID-only LoRA adapter trainer (PyTorch FSDP).

Loads the stage-1 LoRA, merges it into the backbone, attaches a fresh LoRA
and runs SFT on FantasyID localisation data. FSDP shards the model so long
samples (high max_pixels / max_length) fit.

Launch with::

    bash bmvc_v4/adapters/run_fid_adapter_fsdp.sh
or
    torchrun --standalone --nproc_per_node=2 bmvc_v4/adapters/train_fid_adapter_fsdp.py ...
"""
import os


import argparse
import functools
import gc
import json
import logging
from pathlib import Path

import torch
import torch.distributed as dist
from PIL import Image
from torch.utils.data import DataLoader, Dataset, DistributedSampler

from torch.distributed.fsdp import (
    FullyShardedDataParallel as FSDP,
    MixedPrecision,
    ShardingStrategy,
    BackwardPrefetch,
    StateDictType,
    FullStateDictConfig,
)
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy

from peft import LoraConfig, PeftModel, get_peft_model
from transformers import (
    AutoModelForImageTextToText,
    AutoProcessor,
    get_cosine_schedule_with_warmup,
)
from transformers.models.qwen3_vl.modeling_qwen3_vl import (
    Qwen3VLTextDecoderLayer,
    Qwen3VLVisionBlock,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Dataset (identical to the single-GPU trainer)
# ---------------------------------------------------------------------------
class FIDSFTDataset(Dataset):

    def __init__(self, jsonl_path: str):
        self.samples = []
        with open(jsonl_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    self.samples.append(json.loads(line))
        logger.info(f"Loaded {len(self.samples)} samples from {jsonl_path}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def _resolve_user_content(user_content, pil_img):
    out = []
    for c in user_content:
        if c.get("type") == "image":
            out.append({"type": "image", "image": pil_img})
        else:
            out.append(c)
    return out


def build_inputs(processor, sample, device, max_length=16384):
    """Build model inputs for one sample; samples longer than max_length
    are skipped by the caller."""
    messages = sample["messages"]
    img_path = sample["image"]
    try:
        pil_img = Image.open(img_path).convert("RGB")
    except Exception:
        pil_img = Image.new("RGB", (224, 224), (128, 128, 128))

    sys_msg = None
    user_msg = None
    assistant_msg = None
    for m in messages:
        if m["role"] == "system":
            sys_msg = m
        elif m["role"] == "user":
            user_msg = m
        elif m["role"] == "assistant":
            assistant_msg = m
    assert user_msg is not None and assistant_msg is not None

    user_content = _resolve_user_content(user_msg["content"], pil_img)

    chat_full = []
    chat_prompt = []
    if sys_msg is not None:
        chat_full.append({"role": "system", "content": sys_msg["content"]})
        chat_prompt.append({"role": "system", "content": sys_msg["content"]})
    chat_full.append({"role": "user", "content": user_content})
    chat_full.append({
        "role": "assistant",
        "content": assistant_msg["content"]
    })
    chat_prompt.append({"role": "user", "content": user_content})

    full_text = processor.apply_chat_template(chat_full,
                                              tokenize=False,
                                              add_generation_prompt=False)
    prompt_text = processor.apply_chat_template(chat_prompt,
                                                tokenize=False,
                                                add_generation_prompt=True)

    full = processor(
        text=[full_text],
        images=[pil_img],
        return_tensors="pt",
        padding=False,
        truncation=False,
    )
    prompt = processor(
        text=[prompt_text],
        images=[pil_img],
        return_tensors="pt",
        padding=False,
        truncation=False,
    )
    prompt_len = prompt["input_ids"].shape[1]

    full_len = full["input_ids"].shape[1]
    if full_len > max_length:
        # Right-truncation: image tokens are at the START (user turn), so
        # cutting from the right preserves the image and drops only the tail
        # of the CoT — far better than skipping the sample entirely.
        for k in ["input_ids", "attention_mask"]:
            full[k] = full[k][:, :max_length]
        prompt_len = min(prompt_len, max_length)
        full_len = max_length

    input_ids = full["input_ids"].to(device)
    attention_mask = full["attention_mask"].to(device)
    labels = input_ids.clone()
    labels[:, :prompt_len] = -100

    out = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }
    if "pixel_values" in full:
        out["pixel_values"] = full["pixel_values"].to(device,
                                                      dtype=torch.bfloat16)
    if "image_grid_thw" in full:
        out["image_grid_thw"] = full["image_grid_thw"].to(device)
    return out


# ---------------------------------------------------------------------------
# Args
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--model_path",
        default=os.environ.get("TAMPERLENS_BACKBONE", "Qwen/Qwen3-VL-8B-Instruct"),
    )
    p.add_argument("--v2_adapter", required=True)
    p.add_argument("--data_path", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--num_epochs", type=int, default=5)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--grad_accum", type=int, default=2)
    p.add_argument("--max_length", type=int, default=16384)
    p.add_argument("--max_pixels", type=int, default=980 * 980)
    p.add_argument("--lora_r", type=int, default=64)
    p.add_argument("--lora_alpha", type=int, default=128)
    p.add_argument("--lora_dropout", type=float, default=0.05)
    p.add_argument("--save_steps", type=int, default=300)
    p.add_argument("--logging_steps", type=int, default=20)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--warmup_ratio", type=float, default=0.03)
    p.add_argument("--weight_decay", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max_steps", type=int, default=0)
    return p.parse_args()


# ---------------------------------------------------------------------------
# FSDP helpers
# ---------------------------------------------------------------------------
def setup_distributed():
    """Initialize torch.distributed from env (torchrun)."""
    if not dist.is_available():
        raise RuntimeError("torch.distributed not available")
    if not dist.is_initialized():
        dist.init_process_group(backend="nccl")
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    return local_rank, dist.get_rank(), dist.get_world_size()


def is_main():
    return (not dist.is_initialized()) or dist.get_rank() == 0


def save_fsdp_peft(model: FSDP, processor, save_dir: Path):
    """Gather FULL_SHARD weights onto rank 0 and write a PEFT checkpoint."""
    cfg = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
    with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, cfg):
        state = model.state_dict()
    if is_main():
        save_dir.mkdir(parents=True, exist_ok=True)
        # Unwrap FSDP -> PeftModel and let peft write its standard format.
        peft_model = model.module if hasattr(model, "module") else model
        # Load the gathered state into the unwrapped peft model on CPU copy.
        # PEFT save_pretrained will only write adapter weights.
        try:
            peft_model.save_pretrained(save_dir, state_dict=state)
        except TypeError:
            # older peft: just call without state_dict (will pull from params)
            peft_model.save_pretrained(save_dir)
        processor.save_pretrained(save_dir)
    if dist.is_initialized():
        dist.barrier()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    local_rank, rank, world_size = setup_distributed()
    device = torch.device(f"cuda:{local_rank}")

    if is_main():
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
        logger.info(f"FSDP world_size={world_size}  local_rank={local_rank}")

    logger.info(f"[rank {rank}] loading processor from {args.model_path}")
    processor = AutoProcessor.from_pretrained(
        args.model_path,
        max_pixels=args.max_pixels,
    )

    logger.info(f"[rank {rank}] loading base Qwen3-VL-8B")
    # Load to CPU first; FSDP will shard onto each rank's GPU.
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_path,
        dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        low_cpu_mem_usage=True,
    )

    # 1) Load + merge v2 LoRA (still on CPU, then move to GPU for the merge).
    logger.info(
        f"[rank {rank}] loading + merging v2 LoRA from {args.v2_adapter}")
    model = PeftModel.from_pretrained(model,
                                      args.v2_adapter,
                                      is_trainable=False)
    model = model.merge_and_unload()
    gc.collect()

    # 2) Freeze merged base
    for p in model.parameters():
        p.requires_grad = False

    # 3) Attach trainable FID LoRA
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    if is_main():
        model.print_trainable_parameters()
    model.enable_input_require_grads()
    # use_reentrant=True: compatible with flash_attention_2 and nested PEFT.
    # use_reentrant=False has known issues with custom backward kernels.
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": True})
    if is_main():
        logger.info(
            f"gradient_checkpointing={model.is_gradient_checkpointing}")

    # Cast all params to bfloat16 — PEFT initialises LoRA A/B in float32 by
    # default; FSDP requires uniform dtype across flattened param groups.
    model = model.to(torch.bfloat16)

    # --- FSDP wrap -------------------------------------------------------
    auto_wrap = functools.partial(
        transformer_auto_wrap_policy,
        transformer_layer_cls={
            Qwen3VLTextDecoderLayer,
            Qwen3VLVisionBlock,
        },
    )
    mp_policy = MixedPrecision(
        param_dtype=torch.bfloat16,
        reduce_dtype=torch.bfloat16,
        buffer_dtype=torch.bfloat16,
    )

    model = FSDP(
        model,
        sharding_strategy=ShardingStrategy.FULL_SHARD,
        auto_wrap_policy=auto_wrap,
        mixed_precision=mp_policy,
        backward_prefetch=BackwardPrefetch.BACKWARD_PRE,
        device_id=local_rank,
        use_orig_params=
        True,  # required for PEFT (mixed frozen/trainable params)
        limit_all_gathers=True,
        sync_module_states=True,
    )

    if is_main():
        logger.info("FSDP wrap complete")

    # --- Data ------------------------------------------------------------
    dataset = FIDSFTDataset(args.data_path)
    sampler = DistributedSampler(
        dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=True,
        seed=args.seed,
        drop_last=True,
    )

    def _collate(batch):
        return batch[0]

    loader = DataLoader(
        dataset,
        batch_size=1,
        sampler=sampler,
        num_workers=0,
        collate_fn=_collate,
    )

    # --- Optim -----------------------------------------------------------
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(t.numel() for t in trainable)
    if is_main():
        logger.info(
            f"Trainable params (FID LoRA, per-rank shard): {n_trainable:,}")
    optimizer = torch.optim.AdamW(
        trainable,
        lr=args.lr,
        betas=(0.9, 0.95),
        weight_decay=args.weight_decay,
    )

    steps_per_epoch = len(loader) // args.grad_accum
    if args.max_steps > 0:
        total_steps = args.max_steps
    else:
        total_steps = steps_per_epoch * args.num_epochs
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps,
                                                total_steps)

    if is_main():
        logger.info(
            f"Dataset {len(dataset)}  per-rank micro/epoch={len(loader)}  "
            f"total opt steps={total_steps}  warmup={warmup_steps}  "
            f"effective batch = {world_size * args.grad_accum}")

    # --- Train loop ------------------------------------------------------
    global_step = 0
    micro_step = 0
    running = 0.0
    n_acc = 0

    for epoch in range(args.num_epochs):
        sampler.set_epoch(epoch)
        for batch_idx, sample in enumerate(loader):
            micro_step += 1
            try:
                inputs = build_inputs(processor,
                                      sample,
                                      device,
                                      max_length=args.max_length)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model(**inputs, use_cache=False)
                loss = out.loss
                if loss is None or torch.isnan(loss) or torch.isinf(loss):
                    if is_main():
                        logger.warning(f"bad loss at step {batch_idx}, skip")
                    # Still need to participate in collectives — do a dummy
                    # zero-loss backward so other ranks don't desync.
                    loss = (sum(p.sum() for p in trainable) * 0.0)
                (loss / args.grad_accum).backward()
                running += loss.item()
                n_acc += 1
            except torch.cuda.OutOfMemoryError:
                logger.warning(
                    f"[rank {rank}] OOM at {batch_idx}, clear cache "
                    f"(allocated={torch.cuda.memory_allocated()/1e9:.1f}GB)")
                for _v in ("inputs", "out", "loss"):
                    if _v in dir():
                        try:
                            exec(f"del {_v}")
                        except Exception:
                            pass
                gc.collect()
                torch.cuda.empty_cache()
                optimizer.zero_grad()
                continue
            except Exception as e:
                logger.warning(
                    f"[rank {rank}] err {batch_idx}: {type(e).__name__}: {e}")
                # Match the single-GPU trainer: skip the sample. FSDP+
                # use_orig_params tolerates uneven steps across ranks better
                # than vanilla DDP, but we still try to stay in lockstep by
                # zeroing grads on error.
                optimizer.zero_grad()
                continue

            if micro_step % args.grad_accum == 0:
                # FSDP gradient clipping uses the wrapped model's helper.
                model.clip_grad_norm_(args.max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

                if global_step % args.logging_steps == 0 and n_acc > 0 and is_main(
                ):
                    avg = running / n_acc
                    logger.info(
                        f"epoch {epoch+1}/{args.num_epochs} "
                        f"step {global_step}/{total_steps} "
                        f"loss={avg:.4f} lr={scheduler.get_last_lr()[0]:.2e}")
                    running, n_acc = 0.0, 0

                if global_step % args.save_steps == 0:
                    ck = Path(args.output_dir) / f"checkpoint-{global_step}"
                    save_fsdp_peft(model, processor, ck)
                    if is_main():
                        logger.info(f"saved {ck}")

                if args.max_steps > 0 and global_step >= args.max_steps:
                    if is_main():
                        logger.info(
                            f"reached max_steps={args.max_steps}, stop")
                    final = Path(args.output_dir) / "smoke_final"
                    save_fsdp_peft(model, processor, final)
                    if dist.is_initialized():
                        dist.destroy_process_group()
                    return

    final = Path(args.output_dir) / "final"
    save_fsdp_peft(model, processor, final)
    if is_main():
        with open(final / "training_args.json", "w") as f:
            json.dump(vars(args), f, indent=2)
        logger.info(f"DONE. final: {final}")

    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
