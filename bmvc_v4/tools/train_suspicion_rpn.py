"""Train SuspicionRPN head on the FID+OSTF region CSV.

Frozen DINOv3-small backbone; only the linear head is updated.

Usage:
    python -m bmvc_v4.tools.train_suspicion_rpn \
        --csv  artifacts/suspicion_dataset.csv \
        --out  artifacts/suspicion_rpn.pt
"""

from __future__ import annotations

import argparse
import csv
import logging
import math
import time
from pathlib import Path
from typing import List, Tuple

import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from bmvc_v4.tools.suspicion_rpn import SuspicionRPN, preprocess_crop

LOG = logging.getLogger("train_suspicion_rpn")


# --------------------------------------------------------------------------- #
class RegionCropDataset(Dataset):

    def __init__(self, rows: List[dict], augment: bool = False) -> None:
        self.rows = rows
        self.augment = augment

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        r = self.rows[idx]
        try:
            img = Image.open(r["img_path"]).convert("RGB")
        except Exception as exc:  # noqa: BLE001
            LOG.warning("bad image %s: %s", r["img_path"], exc)
            # return a zero-tensor so the batch survives; label still used
            return torch.zeros(3, 224, 224), torch.tensor(float(r["label"]),
                                                          dtype=torch.float32)
        x0, y0, x1, y1 = r["x0"], r["y0"], r["x1"], r["y1"]
        W, H = img.size
        x0 = max(0, min(int(x0), W - 1))
        y0 = max(0, min(int(y0), H - 1))
        x1 = max(0, min(int(x1), W))
        y1 = max(0, min(int(y1), H))
        if x1 <= x0 or y1 <= y0:
            x0, y0, x1, y1 = 0, 0, W, H
        crop = img.crop((x0, y0, x1, y1))
        if self.augment:
            import random as _rnd

            if _rnd.random() < 0.5:
                crop = crop.transpose(Image.FLIP_LEFT_RIGHT)
            if _rnd.random() < 0.5:
                from PIL import ImageEnhance

                f = _rnd.uniform(0.9, 1.1)
                crop = ImageEnhance.Brightness(crop).enhance(f)
        x = preprocess_crop(crop)
        y = torch.tensor(float(r["label"]), dtype=torch.float32)
        return x, y


def read_csv(path: Path) -> List[dict]:
    with path.open() as f:
        return list(csv.DictReader(f))


def coerce_int_fields(rows: List[dict]) -> None:
    for r in rows:
        for k in ("x0", "y0", "x1", "y1", "label"):
            r[k] = int(float(r[k]))


# --------------------------------------------------------------------------- #
def auroc(scores: List[float], labels: List[int]) -> float:
    """Compute ROC-AUC without sklearn (rank-based Mann-Whitney U)."""
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    paired = sorted(zip(scores, labels), key=lambda t: t[0])
    rank_sum_pos = 0.0
    # average-rank handling
    i = 0
    rank = 1
    while i < len(paired):
        j = i
        while j + 1 < len(paired) and paired[j + 1][0] == paired[i][0]:
            j += 1
        avg_rank = (rank + (rank + (j - i))) / 2.0
        for k in range(i, j + 1):
            if paired[k][1] == 1:
                rank_sum_pos += avg_rank
        rank += j - i + 1
        i = j + 1
    u = rank_sum_pos - n_pos * (n_pos + 1) / 2.0
    return u / (n_pos * n_neg)


# --------------------------------------------------------------------------- #
def train(args: argparse.Namespace) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s")

    rows = read_csv(args.csv)
    coerce_int_fields(rows)
    train_rows = [r for r in rows if r.get("fold", "train") == "train"]
    val_rows = [r for r in rows if r.get("fold") == "val"]
    LOG.info("train=%d val=%d total=%d", len(train_rows), len(val_rows),
             len(rows))

    n_pos = sum(r["label"] for r in train_rows)
    n_neg = len(train_rows) - n_pos
    pos_weight = max(1.0, n_neg / max(1, n_pos))
    LOG.info("class balance: pos=%d neg=%d pos_weight=%.2f", n_pos, n_neg,
             pos_weight)

    train_ds = RegionCropDataset(train_rows, augment=True)
    val_ds = RegionCropDataset(val_rows, augment=False)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
    )

    device = torch.device(args.device)
    model = SuspicionRPN().to(device)
    # backbone is already frozen by SuspicionRPN; ensure only head trains
    trainable = [p for p in model.parameters() if p.requires_grad]
    LOG.info("trainable params: %d", sum(p.numel() for p in trainable))

    optim = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        optim, T_max=max(1, args.epochs * len(train_loader)))
    loss_fn = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([pos_weight], device=device))

    best_auroc = -1.0
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for epoch in range(args.epochs):
        model.train()
        running = 0.0
        n_seen = 0
        for step, (x, y) in enumerate(train_loader):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            logits = model(x)
            loss = loss_fn(logits, y)
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
            sched.step()
            running += loss.item() * x.size(0)
            n_seen += x.size(0)
            if step % 50 == 0:
                LOG.info(
                    "ep %d step %d/%d loss=%.4f lr=%.2e",
                    epoch,
                    step,
                    len(train_loader),
                    running / max(1, n_seen),
                    optim.param_groups[0]["lr"],
                )

        # validation
        model.eval()
        all_scores: List[float] = []
        all_labels: List[int] = []
        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(device, non_blocking=True)
                logits = model(x)
                all_scores.extend(torch.sigmoid(logits).cpu().tolist())
                all_labels.extend(int(v) for v in y.tolist())
        val_auroc = auroc(all_scores, all_labels)
        elapsed = time.time() - t0
        LOG.info(
            "ep %d done train_loss=%.4f val_auroc=%.4f elapsed=%.0fs",
            epoch,
            running / max(1, n_seen),
            val_auroc,
            elapsed,
        )
        if not math.isnan(val_auroc) and val_auroc > best_auroc:
            best_auroc = val_auroc
            model.save(out_path)
            LOG.info("saved best to %s (auroc=%.4f)", out_path, best_auroc)

    # always save final too
    model.save(out_path)
    print(f"FINAL val AUROC: {best_auroc:.4f}")
    print(f"checkpoint: {out_path}")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--csv",
        type=Path,
        default=Path("artifacts") / "suspicion_dataset.csv",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=Path("artifacts") / "suspicion_rpn.pt",
    )
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device",
                    default="cuda" if torch.cuda.is_available() else "cpu")
    return ap.parse_args()


if __name__ == "__main__":
    train(parse_args())
