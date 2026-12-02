#!/usr/bin/env python3
"""
Joint evaluation of the fine-tuned headline model on OSTF and FantasyID.

Loads the jointly-trained CoT model, generates predictions for all test images
from both domains, parses domain-specific verdicts, and computes per-domain
and combined metrics following the Vidit et al. (2025) evaluation protocol.

The forensic evidence block of each prompt (text regions, per-region ELA/SRM,
image-level ELA) and the FantasyID OCR text are computed from the test image
itself (bmvc_v4/tamperlens/region_features.py + the text-line proposer in
FantasyID/localization/m1_proposer.py). Install easyocr to get OCR text; with
only OpenCV the proposer still finds text lines but the OCR text is empty.

Usage:
  # Full joint evaluation
  python eval_joint_cot.py --model /path/to/trained/checkpoint

  # Evaluate only OSTF / only FantasyID
  python eval_joint_cot.py --model $TAMPERLENS_CHECKPOINT --ostf-only
  python eval_joint_cot.py --model $TAMPERLENS_CHECKPOINT --fid-only

  # Without forensic evidence
  python eval_joint_cot.py --model $TAMPERLENS_CHECKPOINT --no-evidence

Data layout: --ostf-root (default data/OSTF, needs pks/<method>_test.pk and
the images) and --fid-root (default data/FantasyID, needs test.csv and the
images). TAMPERLENS_DATA changes the "data" prefix.
"""

import argparse
import csv
import json
import os
import pickle
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from tqdm import tqdm
from transformers import AutoModelForImageTextToText, AutoProcessor
from qwen_vl_utils import process_vision_info

# ============================================================================
#  Configuration (env vars with defaults)
# ============================================================================

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DATA_ROOT = os.getenv("TAMPERLENS_DATA", "data")
DEFAULT_BACKBONE = os.getenv("TAMPERLENS_BACKBONE", "Qwen/Qwen3-VL-8B-Instruct")

ALL_METHODS = [
    "anytext",
    "derend",
    "diffste",
    "mostel",
    "srnet",
    "stefann",
    "textdiff",
    "textocr",
    "udifftext",
]

# ============================================================================
#  OSTF data loading
# ============================================================================


def load_ostf_test_records(ostf_root: str):
    """Load all OSTF test records from pickle files."""
    records = []
    pks_dir = os.path.join(ostf_root, "pks")
    for method in ALL_METHODS:
        pk_path = os.path.join(pks_dir, f"{method}_test.pk")
        if not os.path.isfile(pk_path):
            continue
        with open(pk_path, "rb") as f:
            data = pickle.load(f)
        for img_key, ann in data.items():
            bboxes = ann["b"]
            is_tampered = bool(np.any(bboxes[:, 4] == 1))
            records.append({
                "image_path": img_key,
                "h": ann["h"],
                "w": ann["w"],
                "bboxes": bboxes,
                "method": method,
                "is_tampered": is_tampered,
            })
    return records


# ============================================================================
#  FantasyID data loading
# ============================================================================


def load_fid_test_records(fid_root: str):
    """Load FantasyID test records from test.csv."""
    records = []
    csv_path = os.path.join(fid_root, "test.csv")
    if not os.path.isfile(csv_path):
        print(f"  WARNING: {csv_path} not found")
        return records

    with open(csv_path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            is_attack = row["is_attack"].strip().lower() == "true"
            records.append({
                "path":
                row["path"].strip(),
                "is_attack":
                is_attack,
                "attack_type":
                row.get("attack_type", "unknown").strip(),
            })
    return records


# ============================================================================
#  OSTF prompt builder
# ============================================================================


def build_ostf_prompt(evidence: dict, use_evidence: bool = True) -> str:
    """Build OSTF inference prompt, optionally with forensic evidence."""
    if not use_evidence or evidence is None:
        return (
            "Analyze this scene text image for signs of text manipulation. "
            "Examine font consistency, color matching, edge artifacts, and "
            "compression patterns. Provide a step-by-step forensic analysis, "
            "then classify as MANIPULATED or PRISTINE.")

    regions = evidence.get("regions", [])
    n_regions = evidence.get("n_regions", len(regions))

    # OCR_ONLY=1: keep the region structure (boxes) but drop the ELA/SRM
    # scalars, to isolate the contribution of the region layout.
    ocr_only = os.getenv("OCR_ONLY", "0") == "1"

    region_lines = []
    for i, r in enumerate(regions[:15]):
        bbox = r["bbox"]
        if ocr_only:
            region_lines.append(
                f"  Region {i + 1} [{bbox[0]:.0f},{bbox[1]:.0f},"
                f"{bbox[2]:.0f},{bbox[3]:.0f}]")
        else:
            region_lines.append(
                f"  Region {i + 1} [{bbox[0]:.0f},{bbox[1]:.0f},"
                f"{bbox[2]:.0f},{bbox[3]:.0f}]: "
                f"ELA={r['ela_energy']:.3f}, SRM={r['srm_energy']:.3f}")
    if len(regions) > 15:
        region_lines.append(f"  ... and {len(regions) - 15} more regions")
    region_text = "\n".join(region_lines)

    if ocr_only:
        return (
            f"Analyze this scene text image for signs of text manipulation.\n"
            f"\n"
            f"Detected text regions (OCR):\n"
            f"- {n_regions} text regions detected\n"
            f"- Region locations:\n"
            f"{region_text}\n"
            f"\n"
            f"Examine font consistency, color matching, edge artifacts, and "
            f"compression patterns. Provide step-by-step analysis, then classify "
            f"as MANIPULATED or PRISTINE.")

    return (
        f"Analyze this scene text image for signs of text manipulation.\n"
        f"\n"
        f"Forensic evidence from automated analysis:\n"
        f"- {n_regions} text regions detected\n"
        f"- Image ELA: mean={evidence['image_ela_mean']:.3f}, "
        f"std={evidence['image_ela_std']:.3f}\n"
        f"- Per-region measurements:\n"
        f"{region_text}\n"
        f"\n"
        f"Examine font consistency, color matching, edge artifacts, and "
        f"compression patterns. Provide step-by-step analysis, then classify "
        f"as MANIPULATED or PRISTINE.")


# ============================================================================
#  FantasyID prompt builder
# ============================================================================


def build_fid_prompt(
    ocr_text: str,
    evidence: dict = None,
    use_evidence: bool = True,
) -> str:
    """Build FantasyID inference prompt with OCR text and optional evidence."""
    base = (
        "You are analyzing a recaptured photograph of a printed synthetic ID "
        "card, generated for research purposes. This card was first digitally "
        "generated, then physically printed on a PVC card and finally "
        "recaptured via a camera or scanner.\n"
        "\n"
        "Important Context: The ID is entirely artificial. Rendering flaws "
        "from synthetic generation, printing, and recapture are natural and "
        "should be ignored. Focus only on post-recapture digital tampering.\n"
        "\n"
        f"OCR Extracted: {ocr_text}\n")

    if not use_evidence or evidence is None:
        return (base + "\n"
                "Examine text consistency, edge artifacts, and compression "
                "patterns. Provide step-by-step analysis, then classify as "
                "TAMPERED or BONAFIDE.")

    regions = evidence.get("regions", [])
    n_regions = evidence.get("n_regions", len(regions))

    region_lines = []
    for i, r in enumerate(regions[:15]):
        bbox = r.get("bbox", [0, 0, 0, 0])
        field_name = r.get("field_name", f"field_{i+1}")
        region_lines.append(
            f"  Region {i + 1} [{field_name}, {bbox[0]:.0f},{bbox[1]:.0f},"
            f"{bbox[2]:.0f},{bbox[3]:.0f}]: "
            f"ELA={r.get('ela_energy', 0):.3f}, "
            f"SRM={r.get('srm_energy', 0):.3f}")
    if len(regions) > 15:
        region_lines.append(f"  ... and {len(regions) - 15} more regions")
    region_text = "\n".join(region_lines)

    evidence_block = (
        f"\nForensic evidence from automated analysis:\n"
        f"- {n_regions} regions detected\n"
        f"- Image ELA: mean={evidence.get('image_ela_mean', 0):.3f}, "
        f"std={evidence.get('image_ela_std', 0):.3f}\n"
        f"- Per-region measurements:\n"
        f"{region_text}\n")

    return (base + evidence_block + "\n"
            "Examine text consistency, edge artifacts, and compression "
            "patterns. Provide step-by-step analysis, then classify as "
            "TAMPERED or BONAFIDE.")


# ============================================================================
#  Verdict parsers
# ============================================================================


def parse_ostf_verdict(output_text: str) -> str:
    """Parse OSTF verdict. Returns 'manipulated' or 'pristine'."""
    text = output_text.lower()

    # Explicit VERDICT line
    match = re.search(r"verdict:\s*(manipulated|pristine)", text)
    if match:
        return match.group(1)

    # Fallback: keyword counting
    manip_keywords = [
        "manipulated",
        "tampered",
        "forged",
        "fake",
        "altered",
        "synthetic",
    ]
    prist_keywords = [
        "pristine",
        "authentic",
        "genuine",
        "bonafide",
        "unaltered",
        "clean",
    ]

    manip_count = sum(1 for kw in manip_keywords if kw in text)
    prist_count = sum(1 for kw in prist_keywords if kw in text)

    if manip_count > prist_count:
        return "manipulated"
    elif prist_count > manip_count:
        return "pristine"

    # Last resort
    if "not manipulated" in text or "no manipulation" in text or "no signs" in text:
        return "pristine"

    # Conservative default
    return "manipulated"


def parse_fid_verdict(output_text: str) -> str:
    """Parse FantasyID verdict. Returns 'tampered' or 'bonafide'."""
    text = output_text.lower()

    # Explicit VERDICT line
    match = re.search(r"verdict:\s*(tampered|bonafide|bona\s*fide)", text)
    if match:
        v = match.group(1).replace(" ", "")
        return "tampered" if v == "tampered" else "bonafide"

    # Fallback: keyword counting
    tamper_keywords = [
        "tampered",
        "fake",
        "forged",
        "manipulated",
        "altered",
    ]
    bonafide_keywords = [
        "bonafide",
        "bona fide",
        "genuine",
        "authentic",
        "unaltered",
    ]

    tamper_count = sum(1 for kw in tamper_keywords if kw in text)
    bonafide_count = sum(1 for kw in bonafide_keywords if kw in text)

    if tamper_count > bonafide_count:
        return "tampered"
    elif bonafide_count > tamper_count:
        return "bonafide"

    # Last resort
    if "not tampered" in text or "no tampering" in text or "no signs" in text:
        return "bonafide"

    # Conservative default
    return "tampered"


# ============================================================================
#  Model inference helper
# ============================================================================


def generate_response(
    model,
    processor,
    image_path: str,
    prompt_text: str,
    max_new_tokens: int = 512,
) -> str:
    """Run single-image inference and return generated text."""
    messages = [{
        "role":
        "user",
        "content": [
            {
                "type": "image",
                "image": image_path
            },
            {
                "type": "text",
                "text": prompt_text
            },
        ],
    }]

    try:
        text = processor.apply_chat_template(messages,
                                             tokenize=False,
                                             add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        ).to(model.device)

        generated_ids = model.generate(**inputs, max_new_tokens=max_new_tokens)
        generated_ids_trimmed = [
            out_ids[len(in_ids):]
            for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        output_text = processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]
    except Exception as e:
        output_text = f"ERROR: {e}"

    return output_text


# ============================================================================
#  OSTF evaluation
# ============================================================================


def compute_evidence(image_path: str):
    """Evidence record for one test image, computed from its pixels."""
    from bmvc_v4.tamperlens.region_features import image_evidence
    return image_evidence(image_path)


def evaluate_ostf(
    model,
    processor,
    ostf_root: str,
    use_evidence: bool,
    max_new_tokens: int,
    max_samples: int = 0,
):
    """Run OSTF evaluation. Returns (predictions, ground_truths, methods, raw_outputs, records)."""
    print("\n" + "=" * 60)
    print("  OSTF Evaluation")
    print("=" * 60)

    records = load_ostf_test_records(ostf_root)
    if max_samples > 0:
        records = records[:max_samples]
    print(f"  Loaded {len(records)} test images")

    if not records:
        print("  WARNING: No OSTF test records found. Skipping.")
        return [], [], [], [], []

    predictions = []
    ground_truths = []
    methods = []
    raw_outputs = []

    with torch.no_grad():
        for rec in tqdm(records, desc="OSTF"):
            img_path = rec["image_path"]
            full_img_path = os.path.join(ostf_root, img_path)
            gt = "manipulated" if rec["is_tampered"] else "pristine"

            if not os.path.isfile(full_img_path):
                predictions.append("manipulated")
                ground_truths.append(gt)
                methods.append(rec["method"])
                raw_outputs.append(f"ERROR: Image not found: {full_img_path}")
                continue

            evidence = compute_evidence(full_img_path) if use_evidence else None
            prompt_text = build_ostf_prompt(evidence, use_evidence)

            output_text = generate_response(model, processor, full_img_path,
                                            prompt_text, max_new_tokens)

            pred = parse_ostf_verdict(output_text)

            predictions.append(pred)
            ground_truths.append(gt)
            methods.append(rec["method"])
            raw_outputs.append(output_text)

    return predictions, ground_truths, methods, raw_outputs, records


# ============================================================================
#  FantasyID evaluation
# ============================================================================


def evaluate_fid(
    model,
    processor,
    fid_root: str,
    use_evidence: bool,
    max_new_tokens: int,
    max_samples: int = 0,
):
    """Run FantasyID evaluation. Returns (predictions, ground_truths, attack_types, raw_outputs, records)."""
    print("\n" + "=" * 60)
    print("  FantasyID Evaluation")
    print("=" * 60)

    records = load_fid_test_records(fid_root)
    if max_samples > 0:
        records = records[:max_samples]
    print(f"  Loaded {len(records)} test images")

    if not records:
        print("  WARNING: No FantasyID test records found. Skipping.")
        return [], [], [], [], []

    predictions = []
    ground_truths = []
    attack_types = []
    raw_outputs = []

    with torch.no_grad():
        for rec in tqdm(records, desc="FantasyID"):
            rel_path = rec["path"]
            full_img_path = os.path.join(fid_root, rel_path)
            gt = "tampered" if rec["is_attack"] else "bonafide"

            if not os.path.isfile(full_img_path):
                predictions.append("tampered")
                ground_truths.append(gt)
                attack_types.append(rec["attack_type"])
                raw_outputs.append(f"ERROR: Image not found: {full_img_path}")
                continue

            # OCR text and forensic evidence, both from the test image
            image_ev = compute_evidence(full_img_path)
            ocr_text = (image_ev or {}).get("ocr_text", "")
            if not ocr_text:
                ocr_text = "(no OCR text available)"
            evidence = image_ev if use_evidence else None

            prompt_text = build_fid_prompt(ocr_text, evidence, use_evidence)

            output_text = generate_response(model, processor, full_img_path,
                                            prompt_text, max_new_tokens)

            pred = parse_fid_verdict(output_text)

            predictions.append(pred)
            ground_truths.append(gt)
            attack_types.append(rec["attack_type"])
            raw_outputs.append(output_text)

    return predictions, ground_truths, attack_types, raw_outputs, records


# ============================================================================
#  Metrics computation
# ============================================================================


def compute_ostf_metrics(predictions, ground_truths, methods):
    """Compute OSTF metrics and print results."""
    labels = ["pristine", "manipulated"]
    _, _, f1_pc, _ = precision_recall_fscore_support(ground_truths,
                                                     predictions,
                                                     labels=labels,
                                                     average=None,
                                                     zero_division=0)

    f1_pristine = f1_pc[0]
    f1_manipulated = f1_pc[1]
    avg_f1 = (f1_pristine + f1_manipulated) / 2.0
    accuracy = accuracy_score(ground_truths, predictions)

    cm = confusion_matrix(ground_truths, predictions, labels=labels)

    # Per-method breakdown
    per_method = {}
    for method in ALL_METHODS:
        mask = [m == method for m in methods]
        if not any(mask):
            continue
        m_gt = [g for g, m in zip(ground_truths, mask) if m]
        m_pred = [p for p, m in zip(predictions, mask) if m]
        m_acc = accuracy_score(m_gt, m_pred)
        _, _, m_f1, _ = precision_recall_fscore_support(m_gt,
                                                        m_pred,
                                                        labels=labels,
                                                        average=None,
                                                        zero_division=0)
        m_avg_f1 = (m_f1[0] + m_f1[1]) / 2.0
        per_method[method] = {
            "n": len(m_gt),
            "accuracy": float(m_acc),
            "f1_pristine": float(m_f1[0]),
            "f1_manipulated": float(m_f1[1]),
            "avg_f1": float(m_avg_f1),
        }

    return {
        "n_test": len(ground_truths),
        "accuracy": float(accuracy),
        "f1_pristine": float(f1_pristine),
        "f1_manipulated": float(f1_manipulated),
        "avg_f1": float(avg_f1),
        "confusion_matrix": cm.tolist(),
        "per_method": per_method,
    }


def compute_fid_metrics(predictions, ground_truths, attack_types):
    """Compute FantasyID metrics and print results."""
    labels = ["bonafide", "tampered"]
    _, _, f1_pc, _ = precision_recall_fscore_support(ground_truths,
                                                     predictions,
                                                     labels=labels,
                                                     average=None,
                                                     zero_division=0)

    f1_bonafide = f1_pc[0]
    f1_tampered = f1_pc[1]
    avg_f1 = (f1_bonafide + f1_tampered) / 2.0
    accuracy = accuracy_score(ground_truths, predictions)

    cm = confusion_matrix(ground_truths, predictions, labels=labels)

    # Per-attack-type breakdown
    unique_types = sorted(set(attack_types))
    per_attack = {}
    for atype in unique_types:
        mask = [a == atype for a in attack_types]
        if not any(mask):
            continue
        a_gt = [g for g, m in zip(ground_truths, mask) if m]
        a_pred = [p for p, m in zip(predictions, mask) if m]
        a_acc = accuracy_score(a_gt, a_pred)
        _, _, a_f1, _ = precision_recall_fscore_support(a_gt,
                                                        a_pred,
                                                        labels=labels,
                                                        average=None,
                                                        zero_division=0)
        a_avg_f1 = (a_f1[0] + a_f1[1]) / 2.0
        per_attack[atype] = {
            "n": len(a_gt),
            "accuracy": float(a_acc),
            "f1_bonafide": float(a_f1[0]),
            "f1_tampered": float(a_f1[1]),
            "avg_f1": float(a_avg_f1),
        }

    return {
        "n_test": len(ground_truths),
        "accuracy": float(accuracy),
        "f1_bonafide": float(f1_bonafide),
        "f1_tampered": float(f1_tampered),
        "avg_f1": float(avg_f1),
        "confusion_matrix": cm.tolist(),
        "per_attack_type": per_attack,
    }


# ============================================================================
#  Results printing
# ============================================================================


def print_results(ostf_metrics, fid_metrics):
    """Print combined results table."""
    print()
    print("=" * 60)
    print("  JOINT MODEL RESULTS")
    print("=" * 60)

    if ostf_metrics:
        n = ostf_metrics["n_test"]
        print(f"\n  OSTF ({n:,} images):")
        print(f"    Accuracy : {ostf_metrics['accuracy']:.4f}")
        print(
            f"    F1(P)    : {ostf_metrics['f1_pristine']:.4f}  (pristine class)"
        )
        print(
            f"    F1(M)    : {ostf_metrics['f1_manipulated']:.4f}  (manipulated class)"
        )
        print(f"    Avg F1   : {ostf_metrics['avg_f1']:.4f}")

        # Per-method breakdown
        if ostf_metrics.get("per_method"):
            print(f"\n    Per-Method Breakdown:")
            print(
                f"    {'Method':<12s} {'N':>5s} {'Acc':>7s} {'F1(P)':>7s} {'F1(M)':>7s} {'Avg F1':>7s}"
            )
            print(f"    {'-' * 44}")
            for method in ALL_METHODS:
                if method in ostf_metrics["per_method"]:
                    m = ostf_metrics["per_method"][method]
                    print(
                        f"    {method:<12s} {m['n']:>5d} {m['accuracy']:>7.4f} "
                        f"{m['f1_pristine']:>7.4f} {m['f1_manipulated']:>7.4f} "
                        f"{m['avg_f1']:>7.4f}")

        # Confusion matrix
        cm = ostf_metrics["confusion_matrix"]
        print(f"\n    Confusion Matrix:")
        print(f"    {'':>15s} {'Pred P':>8s} {'Pred M':>8s}")
        print(f"    {'GT Pristine':>15s} {cm[0][0]:>8d} {cm[0][1]:>8d}")
        print(f"    {'GT Manipulated':>15s} {cm[1][0]:>8d} {cm[1][1]:>8d}")

    if fid_metrics:
        n = fid_metrics["n_test"]
        print(f"\n  FantasyID ({n:,} images):")
        print(f"    Accuracy : {fid_metrics['accuracy']:.4f}")
        print(
            f"    F1(B)    : {fid_metrics['f1_bonafide']:.4f}  (bonafide class)"
        )
        print(
            f"    F1(T)    : {fid_metrics['f1_tampered']:.4f}  (tampered class)"
        )
        print(f"    Avg F1   : {fid_metrics['avg_f1']:.4f}")

        # Per-attack-type breakdown
        if fid_metrics.get("per_attack_type"):
            print(f"\n    Per-Attack-Type Breakdown:")
            print(
                f"    {'Type':<12s} {'N':>5s} {'Acc':>7s} {'F1(B)':>7s} {'F1(T)':>7s} {'Avg F1':>7s}"
            )
            print(f"    {'-' * 44}")
            for atype, m in sorted(fid_metrics["per_attack_type"].items()):
                print(f"    {atype:<12s} {m['n']:>5d} {m['accuracy']:>7.4f} "
                      f"{m['f1_bonafide']:>7.4f} {m['f1_tampered']:>7.4f} "
                      f"{m['avg_f1']:>7.4f}")

        # Confusion matrix
        cm = fid_metrics["confusion_matrix"]
        print(f"\n    Confusion Matrix:")
        print(f"    {'':>15s} {'Pred B':>8s} {'Pred T':>8s}")
        print(f"    {'GT Bonafide':>15s} {cm[0][0]:>8d} {cm[0][1]:>8d}")
        print(f"    {'GT Tampered':>15s} {cm[1][0]:>8d} {cm[1][1]:>8d}")

    # Comparison with baselines
    if ostf_metrics and fid_metrics:
        ostf_f1 = ostf_metrics["avg_f1"]
        fid_f1 = fid_metrics["avg_f1"]
        print(f"\n  Comparison with Baselines:")
        print(f"    {'Model':<30s} {'OSTF':>8s} {'FID':>8s}")
        print(f"    {'-' * 48}")
        print(
            f"    {'GPT-4o-high (zero-shot)':<30s} {'0.86':>8s} {'0.85':>8s}")
        print(
            f"    {'Qwen-2.5-VL-72B (zero-shot)':<30s} {'0.79':>8s} {'0.56':>8s}"
        )
        print(
            f"    {'Joint EA-CoT (ours)':<30s} {ostf_f1:>8.2f} {fid_f1:>8.2f}")
    elif ostf_metrics:
        ostf_f1 = ostf_metrics["avg_f1"]
        print(f"\n  Comparison with Baselines (OSTF only):")
        print(f"    {'Model':<30s} {'OSTF':>8s}")
        print(f"    {'-' * 40}")
        print(f"    {'GPT-4o-high (zero-shot)':<30s} {'0.86':>8s}")
        print(f"    {'Qwen-2.5-VL-72B (zero-shot)':<30s} {'0.79':>8s}")
        print(f"    {'Joint EA-CoT (ours)':<30s} {ostf_f1:>8.2f}")
    elif fid_metrics:
        fid_f1 = fid_metrics["avg_f1"]
        print(f"\n  Comparison with Baselines (FantasyID only):")
        print(f"    {'Model':<30s} {'FID':>8s}")
        print(f"    {'-' * 40}")
        print(f"    {'GPT-4o-high (zero-shot)':<30s} {'0.85':>8s}")
        print(f"    {'Qwen-2.5-VL-72B (zero-shot)':<30s} {'0.56':>8s}")
        print(f"    {'Joint EA-CoT (ours)':<30s} {fid_f1:>8.2f}")

    print()


# ============================================================================
#  Main
# ============================================================================


def main():
    parser = argparse.ArgumentParser(
        description="Joint evaluation of the headline model on OSTF + FantasyID")
    parser.add_argument(
        "--model",
        default=os.getenv("TAMPERLENS_CHECKPOINT", ""),
        help="trained checkpoint directory (env TAMPERLENS_CHECKPOINT)",
    )
    parser.add_argument(
        "--processor",
        default=DEFAULT_BACKBONE,
        help="processor to fall back to when the checkpoint has none "
        "(env TAMPERLENS_BACKBONE)",
    )
    parser.add_argument("--ostf-root", default=os.path.join(DATA_ROOT, "OSTF"))
    parser.add_argument("--fid-root",
                        default=os.path.join(DATA_ROOT, "FantasyID"))
    parser.add_argument("--out-dir", default="outputs")
    parser.add_argument("--max-samples", type=int, default=0,
                        help="evaluate only the first N images per domain")
    parser.add_argument(
        "--ostf-only",
        action="store_true",
        help="Only evaluate on OSTF",
    )
    parser.add_argument(
        "--fid-only",
        action="store_true",
        help="Only evaluate on FantasyID",
    )
    parser.add_argument(
        "--no-evidence",
        action="store_true",
        help="Skip forensic evidence in prompts",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=512,
        help="Max tokens to generate (default: 512)",
    )
    args = parser.parse_args()
    if not args.model:
        parser.error("--model (or TAMPERLENS_CHECKPOINT) is required")
    MODEL_PATH, PROCESSOR_PATH = args.model, args.processor
    OSTF_ROOT, FID_ROOT = args.ostf_root, args.fid_root
    os.makedirs(args.out_dir, exist_ok=True)
    METRICS_FILE = os.path.join(args.out_dir, "joint_cot_metrics.json")
    OUTPUT_FILE = os.path.join(args.out_dir, "joint_cot_predictions.jsonl")

    if args.ostf_only and args.fid_only:
        print("ERROR: --ostf-only and --fid-only are mutually exclusive")
        sys.exit(1)

    run_ostf = not args.fid_only
    run_fid = not args.ostf_only
    use_evidence = not args.no_evidence

    start_time = datetime.now()
    print("=" * 60)
    print("  Joint CoT Evaluation")
    print("=" * 60)
    print(f"  Started   : {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  Model     : {MODEL_PATH}")
    print(f"  Evidence  : {'Yes' if use_evidence else 'No'}")
    print(f"  Domains   : {'OSTF' if run_ostf else ''}"
          f"{' + ' if run_ostf and run_fid else ''}"
          f"{'FantasyID' if run_fid else ''}")
    print(f"  Max tokens: {args.max_new_tokens}")
    print()

    # ------------------------------------------------------------------
    #  Load model (once)
    # ------------------------------------------------------------------
    print("Loading model...")
    model = AutoModelForImageTextToText.from_pretrained(MODEL_PATH,
                                                        torch_dtype="auto",
                                                        device_map="auto")
    model.eval()

    print("Loading processor...")
    # A fine-tuned checkpoint normally ships its own processor files; fall
    # back to the backbone processor otherwise.
    try:
        processor = AutoProcessor.from_pretrained(MODEL_PATH)
    except Exception:
        processor = AutoProcessor.from_pretrained(PROCESSOR_PATH)
    if not getattr(processor, "chat_template", None):
        base = AutoProcessor.from_pretrained(PROCESSOR_PATH)
        processor.chat_template = base.chat_template
        if hasattr(processor, "tokenizer"):
            processor.tokenizer.chat_template = base.chat_template

    print("Model loaded.\n")

    # ------------------------------------------------------------------
    #  Run evaluations
    # ------------------------------------------------------------------
    ostf_metrics = None
    fid_metrics = None
    all_prediction_entries = []

    # OSTF
    if run_ostf:
        ostf_preds, ostf_gts, ostf_methods, ostf_outputs, ostf_records = (
            evaluate_ostf(
                model,
                processor,
                OSTF_ROOT,
                use_evidence,
                args.max_new_tokens,
                args.max_samples,
            ))
        if ostf_preds:
            ostf_metrics = compute_ostf_metrics(ostf_preds, ostf_gts,
                                                ostf_methods)

            # Collect prediction entries
            for i, rec in enumerate(ostf_records):
                all_prediction_entries.append({
                    "domain":
                    "OSTF",
                    "image_path":
                    rec["image_path"],
                    "method":
                    rec["method"],
                    "ground_truth":
                    ostf_gts[i],
                    "prediction":
                    ostf_preds[i],
                    "raw_output":
                    ostf_outputs[i][:500],
                })

    # FantasyID
    if run_fid:
        fid_preds, fid_gts, fid_atypes, fid_outputs, fid_records = (
            evaluate_fid(
                model,
                processor,
                FID_ROOT,
                use_evidence,
                args.max_new_tokens,
                args.max_samples,
            ))
        if fid_preds:
            fid_metrics = compute_fid_metrics(fid_preds, fid_gts, fid_atypes)

            # Collect prediction entries
            for i, rec in enumerate(fid_records):
                all_prediction_entries.append({
                    "domain":
                    "FantasyID",
                    "image_path":
                    rec["path"],
                    "attack_type":
                    rec["attack_type"],
                    "ground_truth":
                    fid_gts[i],
                    "prediction":
                    fid_preds[i],
                    "raw_output":
                    fid_outputs[i][:500],
                })

    # ------------------------------------------------------------------
    #  Print combined results
    # ------------------------------------------------------------------
    print_results(ostf_metrics, fid_metrics)

    # ------------------------------------------------------------------
    #  Save metrics
    # ------------------------------------------------------------------
    combined_metrics = {
        "model": MODEL_PATH,
        "use_evidence": use_evidence,
        "max_new_tokens": args.max_new_tokens,
        "timestamp": start_time.isoformat(),
    }
    if ostf_metrics:
        combined_metrics["ostf"] = ostf_metrics
    if fid_metrics:
        combined_metrics["fid"] = fid_metrics

    with open(METRICS_FILE, "w") as f:
        json.dump(combined_metrics, f, indent=2)
    print(f"  Metrics saved to {METRICS_FILE}")

    # ------------------------------------------------------------------
    #  Save predictions
    # ------------------------------------------------------------------
    with open(OUTPUT_FILE, "w") as f:
        for entry in all_prediction_entries:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    print(
        f"  Predictions saved to {OUTPUT_FILE} ({len(all_prediction_entries)} entries)"
    )

    end_time = datetime.now()
    print(f"\n  Total time: {end_time - start_time}")


if __name__ == "__main__":
    main()
