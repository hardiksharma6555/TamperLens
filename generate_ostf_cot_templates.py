#!/usr/bin/env python3
"""
Phase 2: Generate template-based Chain-of-Thought training annotations for OSTF.

Uses ground-truth labels + forensic evidence from Phase 1 to produce structured
CoT reasoning for each training image. Multiple template variants prevent
the student model from memorizing exact phrasing.

Requires: data/OSTF/evidence_cache.json (from generate_ostf_evidence.py)
Output:   data/OSTF/cot_annotations.json

Usage:
  python generate_ostf_cot_templates.py
  python generate_ostf_cot_templates.py --evidence data/OSTF/evidence_cache.json
"""

import argparse
import json
import os
import random
import sys
from pathlib import Path


# ============================================================================
#  Template definitions
# ============================================================================

# --- MANIPULATED image templates ---

MANIPULATED_TEMPLATES = [
    # Template 1: Detailed forensic analysis
    lambda e: f"""Step 1 - Visual Assessment: This scene text image contains {e['n_regions']} text regions. Upon careful examination, {e['n_tampered']} region(s) exhibit characteristics consistent with digital text manipulation.

Step 2 - Artifact Analysis: {_describe_tampered_v1(e)}

Step 3 - Evidence Integration: Error Level Analysis reveals elevated ELA energy in the tampered regions (avg={_avg_tampered_ela(e):.3f}) compared to authentic regions (avg={_avg_real_ela(e):.3f}). This {_ela_ratio_desc(e)} is a strong indicator of post-capture editing. SRM high-pass filter responses corroborate the presence of manipulation artifacts.

Step 4 - Verdict: The forensic evidence from {e['n_tampered']} out of {e['n_regions']} text regions indicates this image has been digitally altered with synthetic text.

VERDICT: MANIPULATED
CONFIDENCE: {_confidence(e)}""",

    # Template 2: Region-focused analysis
    lambda e: f"""Step 1 - Visual Assessment: Examining this scene text image with {e['n_regions']} annotated text regions. Initial inspection suggests potential manipulation in {e['n_tampered']} region(s).

Step 2 - Artifact Analysis: {_describe_tampered_v2(e)}

Step 3 - Evidence Integration: The quantitative forensic analysis supports the visual assessment. {_ela_comparison(e)} The image-level ELA statistics (mean={e['image_ela_mean']:.3f}, std={e['image_ela_std']:.3f}) show {_uniformity_desc(e)}, further suggesting localized editing.

Step 4 - Verdict: Multiple forensic indicators converge on the conclusion that {e['n_tampered']} text region(s) in this image have been synthetically generated or replaced.

VERDICT: MANIPULATED
CONFIDENCE: {_confidence(e)}""",

    # Template 3: Comparative analysis
    lambda e: f"""Step 1 - Visual Assessment: This image features {e['n_regions']} text regions in a scene context. Comparing text regions reveals inconsistencies pointing to {e['n_tampered']} manipulated region(s).

Step 2 - Artifact Analysis: {_describe_tampered_v3(e)}

Step 3 - Evidence Integration: {_comparative_evidence(e)}

Step 4 - Verdict: Based on the combined visual and forensic analysis, this scene text image contains digitally manipulated text regions.

VERDICT: MANIPULATED
CONFIDENCE: {_confidence(e)}""",
]

# --- PRISTINE image templates ---

PRISTINE_TEMPLATES = [
    # Template 1
    lambda e: f"""Step 1 - Visual Assessment: This scene text image contains {e['n_regions']} text regions. All text appears naturally embedded in the scene environment with consistent visual properties.

Step 2 - Artifact Analysis: The text regions demonstrate uniform rendering quality. Font characteristics, color saturation, and edge sharpness are consistent across all regions. No blending artifacts or boundary discontinuities are visible.

Step 3 - Evidence Integration: ELA energy is uniformly distributed across all regions (image mean={e['image_ela_mean']:.3f}, std={e['image_ela_std']:.3f}), indicating consistent compression history. SRM responses (mean={e['image_srm_mean']:.3f}) show no localized high-frequency anomalies typical of text insertion.

Step 4 - Verdict: All {e['n_regions']} text regions are consistent with natural scene capture. No forensic indicators of manipulation detected.

VERDICT: PRISTINE
CONFIDENCE: {_pristine_confidence(e)}""",

    # Template 2
    lambda e: f"""Step 1 - Visual Assessment: Examining {e['n_regions']} text regions in this scene. The text integrates naturally with the background, showing expected lighting and perspective properties.

Step 2 - Artifact Analysis: Cross-region comparison reveals consistent text rendering. Color temperature matches the scene illumination. Edge profiles are natural with expected anti-aliasing. No compression boundary artifacts detected between text and background.

Step 3 - Evidence Integration: Forensic measurements confirm visual assessment. ELA distribution is homogeneous (mean={e['image_ela_mean']:.3f}). The absence of elevated ELA energy in any specific text region rules out localized post-processing. SRM analysis shows uniform high-frequency content.

Step 4 - Verdict: This image shows no signs of text manipulation. All text regions are authentic scene text.

VERDICT: PRISTINE
CONFIDENCE: {_pristine_confidence(e)}""",

    # Template 3
    lambda e: f"""Step 1 - Visual Assessment: Scene text image with {e['n_regions']} text regions. Visual inspection shows natural text placement with consistent perspective and lighting.

Step 2 - Artifact Analysis: Text regions exhibit expected photographic characteristics — natural blur consistency, appropriate color depth, and realistic edge transitions. No region shows signs of digital insertion or replacement.

Step 3 - Evidence Integration: Quantitative analysis supports authenticity. ELA energy (mean={e['image_ela_mean']:.3f}, std={e['image_ela_std']:.3f}) shows no suspicious outliers. The uniform SRM response (mean={e['image_srm_mean']:.3f}) across the image confirms consistent processing history.

Step 4 - Verdict: All forensic indicators are consistent with an unaltered image. No text manipulation detected.

VERDICT: PRISTINE
CONFIDENCE: {_pristine_confidence(e)}""",
]


# ============================================================================
#  Helper functions for template filling
# ============================================================================

def _avg_tampered_ela(e):
    vals = [r["ela_energy"] for r in e["regions"] if r["label"] == 1]
    return sum(vals) / max(len(vals), 1)


def _avg_real_ela(e):
    vals = [r["ela_energy"] for r in e["regions"] if r["label"] == 0]
    return sum(vals) / max(len(vals), 1)


def _ela_ratio_desc(e):
    t_ela = _avg_tampered_ela(e)
    r_ela = _avg_real_ela(e)
    if r_ela < 0.001:
        return "discrepancy"
    ratio = t_ela / (r_ela + 1e-6)
    if ratio > 2.0:
        return "significant discrepancy"
    elif ratio > 1.3:
        return "moderate discrepancy"
    else:
        return "subtle discrepancy"


def _uniformity_desc(e):
    if e["image_ela_std"] > 0.1:
        return "notable non-uniformity in compression artifacts"
    elif e["image_ela_std"] > 0.05:
        return "moderate variation in compression patterns"
    else:
        return "subtle variations that warrant closer inspection"


def _confidence(e):
    t_ela = _avg_tampered_ela(e)
    r_ela = _avg_real_ela(e)
    ratio = t_ela / (r_ela + 1e-6)
    if ratio > 2.0 and e["n_tampered"] > 2:
        return "high"
    elif ratio > 1.3 or e["n_tampered"] > 1:
        return "medium"
    else:
        return "medium"


def _pristine_confidence(e):
    if e["image_ela_std"] < 0.05:
        return "high"
    elif e["image_ela_std"] < 0.1:
        return "high"
    else:
        return "medium"


def _describe_tampered_v1(e):
    tampered = [r for r in e["regions"] if r["label"] == 1]
    if not tampered:
        return "Subtle manipulation artifacts detected in text boundary regions."
    parts = []
    for i, r in enumerate(tampered[:3]):  # limit to 3 for brevity
        parts.append(
            f"Region at [{r['bbox'][0]:.0f},{r['bbox'][1]:.0f},{r['bbox'][2]:.0f},{r['bbox'][3]:.0f}] "
            f"shows ELA energy of {r['ela_energy']:.3f} (SRM: {r['srm_energy']:.3f}), "
            f"indicating compression inconsistency with the surrounding area"
        )
    desc = ". ".join(parts) + "."
    if len(tampered) > 3:
        desc += f" {len(tampered) - 3} additional region(s) show similar patterns."
    return desc


def _describe_tampered_v2(e):
    tampered = [r for r in e["regions"] if r["label"] == 1]
    authentic = [r for r in e["regions"] if r["label"] == 0]
    if not tampered:
        return "Minor inconsistencies suggest localized editing."
    t_avg_ela = sum(r["ela_energy"] for r in tampered) / len(tampered)
    a_avg_ela = sum(r["ela_energy"] for r in authentic) / max(len(authentic), 1)
    return (
        f"The {len(tampered)} tampered text region(s) show distinct characteristics: "
        f"average ELA energy {t_avg_ela:.3f} versus {a_avg_ela:.3f} for authentic regions. "
        f"Font rendering in the manipulated regions lacks the natural anti-aliasing "
        f"and color depth of the authentic text."
    )


def _describe_tampered_v3(e):
    tampered = [r for r in e["regions"] if r["label"] == 1]
    if not tampered:
        return "Subtle differences between text regions suggest manipulation."
    max_ela = max(r["ela_energy"] for r in tampered)
    min_authentic_ela = min(
        (r["ela_energy"] for r in e["regions"] if r["label"] == 0),
        default=0.0,
    )
    return (
        f"Comparing {e['n_regions']} text regions side by side reveals {len(tampered)} "
        f"outlier(s). The highest ELA energy among tampered regions ({max_ela:.3f}) "
        f"contrasts with authentic text regions. Text boundary analysis shows "
        f"rendering differences in the manipulated areas."
    )


def _ela_comparison(e):
    t_ela = _avg_tampered_ela(e)
    r_ela = _avg_real_ela(e)
    return (
        f"Tampered region ELA (avg={t_ela:.3f}) vs authentic (avg={r_ela:.3f}) "
        f"shows a clear forensic signature."
    )


def _comparative_evidence(e):
    t_ela = _avg_tampered_ela(e)
    r_ela = _avg_real_ela(e)
    ratio = t_ela / (r_ela + 1e-6)
    if ratio > 1.5:
        return (
            f"ELA analysis provides strong evidence: tampered regions average {t_ela:.3f} "
            f"versus {r_ela:.3f} for authentic text — a {ratio:.1f}x ratio indicating "
            f"different compression histories. SRM filter responses (image mean={e['image_srm_mean']:.3f}) "
            f"further highlight manipulation traces at text boundaries."
        )
    else:
        return (
            f"While the ELA difference between tampered ({t_ela:.3f}) and authentic "
            f"({r_ela:.3f}) regions is subtle, the combined SRM response and visual "
            f"artifact analysis provide sufficient evidence of manipulation."
        )


# ============================================================================
#  Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser()
    ostf = os.path.join(os.environ.get("TAMPERLENS_DATA", "data"), "OSTF")
    parser.add_argument("--evidence", default=os.path.join(ostf, "evidence_cache.json"))
    parser.add_argument("--output", default=os.path.join(ostf, "cot_annotations.json"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    evidence_path = args.evidence

    output_path = args.output

    random.seed(args.seed)

    # Load evidence
    print(f"Loading evidence from {evidence_path}...")
    with open(evidence_path) as f:
        evidence_cache = json.load(f)
    print(f"  {len(evidence_cache)} images")

    # Generate CoT annotations
    cot_annotations = {}
    n_manipulated = 0
    n_pristine = 0

    for img_path, evidence in evidence_cache.items():
        if evidence["is_tampered"]:
            template = random.choice(MANIPULATED_TEMPLATES)
            cot_text = template(evidence)
            n_manipulated += 1
        else:
            template = random.choice(PRISTINE_TEMPLATES)
            cot_text = template(evidence)
            n_pristine += 1

        cot_annotations[img_path] = cot_text

    print(f"\nGenerated CoT annotations:")
    print(f"  Manipulated: {n_manipulated}")
    print(f"  Pristine:    {n_pristine}")
    print(f"  Total:       {len(cot_annotations)}")

    # Save
    with open(output_path, "w") as f:
        json.dump(cot_annotations, f, indent=1)
    print(f"Saved to {output_path} ({os.path.getsize(output_path) / 1024:.0f} KB)")

    # Print a sample
    sample_key = next(
        (k for k, v in evidence_cache.items() if v["is_tampered"]), None
    )
    if sample_key:
        print(f"\n--- Sample MANIPULATED CoT ({sample_key}) ---")
        print(cot_annotations[sample_key][:500])
        print("...")

    sample_key = next(
        (k for k, v in evidence_cache.items() if not v["is_tampered"]), None
    )
    if sample_key:
        print(f"\n--- Sample PRISTINE CoT ({sample_key}) ---")
        print(cot_annotations[sample_key][:500])
        print("...")


if __name__ == "__main__":
    main()
