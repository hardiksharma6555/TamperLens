"""Smoke test for SuspicionRPN: pick 3 FID train images from the evidence
cache, dummy-forward the regions through an untrained head, and verify
shapes, ranking, and sigmoid range. No GT comparison — just plumbing.

Run from the repository root (needs data/FantasyID/evidence_cache.json from
generate_fantasyid_evidence.py):
    python -m bmvc_v4.tools.test_suspicion_rpn
"""

from __future__ import annotations

import json
import logging
import os
import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from bmvc_v4.tools.suspicion_rpn import SuspicionRPN, load_dinov3_backbone  # noqa: E402

LOG = logging.getLogger("test_suspicion_rpn")

FID_ROOT = Path(os.environ.get("TAMPERLENS_DATA", "data")) / "FantasyID"


def pick_three_fid_samples() -> list[tuple[Path, list[dict]]]:
    cache = json.loads((FID_ROOT / "evidence_cache.json").read_text())
    picks: list[tuple[Path, list[dict]]] = []
    for rel, entry in cache.items():
        if not rel.startswith("train/"):
            continue
        img_path = (FID_ROOT / rel).resolve()
        if not img_path.exists():
            continue
        regions = [{
            "bbox": r["bbox"],
            "provenance": r.get("provenance")
        } for r in entry.get("regions", [])
                   if r.get("bbox") and len(r["bbox"]) == 4]
        if not regions:
            continue
        picks.append((img_path, regions))
        if len(picks) == 3:
            break
    return picks


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    # ------------------------------------------------------------------ #
    # Build model. If the backbone cannot load (no network / no timm), we
    # substitute a tiny stub so the smoke test still validates the head /
    # cropping / ranking plumbing without external deps.
    # ------------------------------------------------------------------ #
    try:
        model = SuspicionRPN()
        LOG.info("loaded real DINO backbone")
    except Exception as exc:  # noqa: BLE001
        LOG.warning("backbone load failed (%s); using stub", exc)

        class _StubBackbone(torch.nn.Module):
            source = "stub"

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                # mean-pool the image to a 384-d feature
                B = x.shape[0]
                feat = x.mean(dim=(2, 3))  # [B, 3]
                return feat.repeat(1, 128)[:, :384]

        model = SuspicionRPN(backbone=_StubBackbone())

    model.eval()

    # ------------------------------------------------------------------ #
    # Dummy forward on a fixed-size batch
    # ------------------------------------------------------------------ #
    dummy = torch.randn(4, 3, 224, 224)
    with torch.no_grad():
        logits = model(dummy)
    assert logits.shape == (4, ), f"bad logit shape: {logits.shape}"
    probs = torch.sigmoid(logits)
    assert ((probs >= 0) & (probs <= 1)).all(), "sigmoid out of range"
    LOG.info("dummy forward OK: logits=%s", logits.tolist())

    # ------------------------------------------------------------------ #
    # Real images: score and verify ranking
    # ------------------------------------------------------------------ #
    samples = pick_three_fid_samples()
    if not samples:
        LOG.error("no FID samples found at %s", FID_ROOT)
        return 1

    for img_path, regions in samples:
        ranked = model.score(img_path, regions, device="cpu", batch_size=8)
        assert len(ranked) == len(regions), "score() dropped regions"
        # descending order
        s = [r["suspicion"] for r in ranked]
        assert all(s[i] >= s[i + 1]
                   for i in range(len(s) - 1)), "not sorted desc"
        # all scores in [0,1]
        assert all(0.0 <= v <= 1.0 for v in s), "score out of range"
        top = ranked[0]
        LOG.info(
            "img=%s n_regions=%d top_suspicion=%.4f top_bbox=%s top_prov=%s",
            img_path.name,
            len(ranked),
            top["suspicion"],
            top["bbox"],
            top.get("provenance"),
        )

    # ------------------------------------------------------------------ #
    # Save / load round-trip
    # ------------------------------------------------------------------ #
    ckpt = Path(tempfile.mkdtemp()) / "suspicion_rpn_smoke.pt"
    model.save(ckpt)
    assert ckpt.exists() and ckpt.stat().st_size > 0
    model2 = SuspicionRPN(backbone=model.backbone)
    model2.load(ckpt)
    with torch.no_grad():
        l1 = model(dummy)
        l2 = model2(dummy)
    assert torch.allclose(l1, l2, atol=1e-5), "save/load mismatch"
    LOG.info("save/load round-trip OK")

    print("SMOKE TEST PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
