#!/usr/bin/env python3
"""A5 tool-agent SFT trainer — 2-GPU FSDP.

Loads (base Qwen3-VL-8B + v2 LoRA merged), attaches a fresh LoRA, and
fine-tunes on multi-turn tool-call traces. Only the assistant turns are
supervised; user image turns + <tool_result> turns are masked to -100.

Layout follows `bmvc_v4/adapters/train_fid_adapter_fsdp.py`; only the
dataset / chat-template rendering / per-token label masking differ.

Launch with::

    bash bmvc_v4/tool_agent/run_a5_sft.sh
"""
import os


import argparse
import functools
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
# Dataset
# ---------------------------------------------------------------------------
class AgentTraceDataset(Dataset):

    def __init__(self, jsonl_path: str):
        self.samples = []
        with open(jsonl_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    self.samples.append(json.loads(line))
        logger.info(f"Loaded {len(self.samples)} traces from {jsonl_path}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def _resolve_user_content(user_content, pil_img):
    out = []
    for c in user_content:
        if isinstance(c, dict) and c.get("type") == "image":
            out.append({"type": "image", "image": pil_img})
        else:
            out.append(c)
    return out


def _normalize_messages(raw_messages, pil_img, system_prompt):
    """Inject system prompt (if missing) and swap image-path -> PIL."""
    msgs = []
    has_sys = any(m.get("role") == "system" for m in raw_messages)
    if not has_sys and system_prompt:
        msgs.append({"role": "system", "content": system_prompt})
    for m in raw_messages:
        role = m["role"]
        content = m["content"]
        if role == "user" and isinstance(content, list):
            content = _resolve_user_content(content, pil_img)
        msgs.append({"role": role, "content": content})
    return msgs


def _find_assistant_spans(input_ids, asst_header_ids, im_end_id):
    """Return list of (start, end) token spans (inclusive of header, inclusive
    of <|im_end|>) for every assistant turn in `input_ids` (1D list)."""
    spans = []
    n = len(input_ids)
    hlen = len(asst_header_ids)
    i = 0
    while i <= n - hlen:
        if input_ids[i:i + hlen] == asst_header_ids:
            # find next im_end after this header
            j = i + hlen
            while j < n and input_ids[j] != im_end_id:
                j += 1
            # include the im_end token itself in the supervised span
            end = j if j < n else n - 1
            spans.append((i, end))
            i = end + 1
        else:
            i += 1
    return spans


def build_inputs(processor,
                 sample,
                 device,
                 system_prompt,
                 asst_header_ids,
                 im_end_id,
                 max_length=12288):
    """Render full multi-turn chat, then mask everything outside assistant
    spans to -100. Raises if rendered length > max_length so the caller can
    skip the sample (preserves image-pad alignment)."""
    img_path = sample.get("image_path") or sample.get("image")
    try:
        pil_img = Image.open(img_path).convert("RGB")
    except Exception:
        pil_img = Image.new("RGB", (224, 224), (128, 128, 128))

    messages = _normalize_messages(sample["messages"], pil_img, system_prompt)

    full_text = processor.apply_chat_template(messages,
                                              tokenize=False,
                                              add_generation_prompt=False)

    full = processor(
        text=[full_text],
        images=[pil_img],
        return_tensors="pt",
        padding=False,
        truncation=False,
    )
    full_len = full["input_ids"].shape[1]
    if full_len > max_length:
        raise ValueError(
            f"Sample exceeds max_length={max_length} (got {full_len}); skip")

    input_ids_t = full["input_ids"]
    ids_list = input_ids_t[0].tolist()

    labels = torch.full_like(input_ids_t, -100)
    spans = _find_assistant_spans(ids_list, asst_header_ids, im_end_id)
    if not spans:
        raise ValueError("no assistant spans found; skip")
    for (s, e) in spans:
        # Supervise the assistant *content* — skip the "<|im_start|>assistant\n"
        # header tokens themselves but keep through <|im_end|>.
        content_start = s + len(asst_header_ids)
        if content_start <= e:
            labels[0, content_start:e + 1] = input_ids_t[0,
                                                         content_start:e + 1]

    out = {
        "input_ids": input_ids_t.to(device),
        "attention_mask": full["attention_mask"].to(device),
        "labels": labels.to(device),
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
    p.add_argument("--system_prompt_path", default="")
    p.add_argument("--num_epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--grad_accum", type=int, default=2)
    p.add_argument("--max_length", type=int, default=12288)
    p.add_argument("--max_pixels", type=int, default=448 * 448)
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
    cfg = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
    with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, cfg):
        state = model.state_dict()
    if is_main():
        save_dir.mkdir(parents=True, exist_ok=True)
        peft_model = model.module if hasattr(model, "module") else model
        try:
            peft_model.save_pretrained(save_dir, state_dict=state)
        except TypeError:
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

    # Pre-tokenize the assistant-header marker and <|im_end|> id so we can
    # locate assistant spans inside the rendered chat.
    tok = processor.tokenizer
    asst_header_ids = tok.encode("<|im_start|>assistant\n",
                                 add_special_tokens=False)
    im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
    if im_end_id is None or im_end_id < 0:
        raise RuntimeError("<|im_end|> token not found in tokenizer vocab")
    if is_main():
        logger.info(
            f"asst_header_ids={asst_header_ids}  im_end_id={im_end_id}")

    # Optional system prompt
    system_prompt = ""
    if args.system_prompt_path and Path(args.system_prompt_path).exists():
        system_prompt = Path(args.system_prompt_path).read_text().strip()
        if is_main():
            logger.info(f"system prompt: {len(system_prompt)} chars")

    logger.info(f"[rank {rank}] loading base Qwen3-VL-8B")
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        low_cpu_mem_usage=True,
    )

    logger.info(
        f"[rank {rank}] loading + merging v2 LoRA from {args.v2_adapter}")
    model = PeftModel.from_pretrained(model,
                                      args.v2_adapter,
                                      is_trainable=False)
    model = model.merge_and_unload()

    for p in model.parameters():
        p.requires_grad = False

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
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False})

    # Cast all params to bfloat16 — PEFT initialises LoRA A/B in float32 by
    # default; FSDP requires uniform dtype across flattened param groups.
    model = model.to(torch.bfloat16)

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
        use_orig_params=True,
        limit_all_gathers=True,
        sync_module_states=True,
    )
    if is_main():
        logger.info("FSDP wrap complete")

    # --- Data ------------------------------------------------------------
    dataset = AgentTraceDataset(args.data_path)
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

    trainable = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(t.numel() for t in trainable)
    if is_main():
        logger.info(
            f"Trainable params (A5 LoRA, per-rank shard): {n_trainable:,}")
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
    n_skip_overflow = 0

    for epoch in range(args.num_epochs):
        sampler.set_epoch(epoch)
        for batch_idx, sample in enumerate(loader):
            micro_step += 1
            try:
                inputs = build_inputs(
                    processor,
                    sample,
                    device,
                    system_prompt=system_prompt,
                    asst_header_ids=asst_header_ids,
                    im_end_id=im_end_id,
                    max_length=args.max_length,
                )
                # Sanity: at least one supervised token
                if (inputs["labels"] != -100).sum().item() == 0:
                    raise ValueError("no supervised tokens; skip")
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model(**inputs, use_cache=False)
                loss = out.loss
                if loss is None or torch.isnan(loss) or torch.isinf(loss):
                    if is_main():
                        logger.warning(f"bad loss at step {batch_idx}, skip")
                    loss = (sum(p.sum() for p in trainable) * 0.0)
                (loss / args.grad_accum).backward()
                running += loss.item()
                n_acc += 1
            except torch.cuda.OutOfMemoryError:
                logger.warning(
                    f"[rank {rank}] OOM at {batch_idx}, clear cache")
                torch.cuda.empty_cache()
                optimizer.zero_grad()
                continue
            except Exception as e:
                msg = str(e)
                if "exceeds max_length" in msg:
                    n_skip_overflow += 1
                logger.warning(
                    f"[rank {rank}] err {batch_idx}: {type(e).__name__}: {e}")
                optimizer.zero_grad()
                continue

            if micro_step % args.grad_accum == 0:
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
                        f"loss={avg:.4f} lr={scheduler.get_last_lr()[0]:.2e} "
                        f"skip_overflow={n_skip_overflow}")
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
        logger.info(
            f"DONE. final: {final}  total_skip_overflow={n_skip_overflow}")

    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
