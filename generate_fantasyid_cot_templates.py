#!/usr/bin/env python3
"""
Phase 2: Generate CoT (Chain-of-Thought) annotations for FantasyID training images.

For each training image, generates a 4-step forensic CoT annotation using
evidence from Phase 1. Uses 3 template variants per class to prevent memorization.

Output: data/FantasyID/cot_annotations.json

Runs on CPU. No GPU needed.

Usage:
  python generate_fantasyid_cot_templates.py
"""

import json
import os
import random
import sys

random.seed(42)


# ============================================================================
#  TAMPERED CoT templates (3 variants)
# ============================================================================

def tampered_template_v1(ev: dict) -> str:
    """Tampered variant 1: Emphasizes recapture context and ELA differences."""
    altered = [r for r in ev["regions"] if r["provenance"] == "altered"]
    original = [r for r in ev["regions"] if r["provenance"] == "original"]
    altered_names = ", ".join(r["field_name"] for r in altered) if altered else "unknown fields"

    # Compute ELA difference between altered and original regions
    altered_ela_mean = sum(r["ela_energy"] for r in altered) / max(len(altered), 1)
    original_ela_mean = sum(r["ela_energy"] for r in original) / max(len(original), 1)

    ocr_snippet = ev.get("ocr_text", "")[:200]
    if ocr_snippet:
        ocr_line = f'OCR content reads: "{ocr_snippet}"'
    else:
        ocr_line = "OCR text not available for this image."

    return f"""Step 1 - Initial Assessment:
This is a recaptured ID card photograph. The image shows signs of a synthetic ID that was printed and then recaptured via camera or scanner. The overall image ELA mean is {ev['image_ela_mean']:.4f} with std {ev['image_ela_std']:.4f}. {ocr_line}

Step 2 - Region-Level Forensic Analysis:
{ev['n_regions']} annotated regions were detected. Among these, {len(altered)} region(s) ({altered_names}) show evidence of post-recapture digital manipulation. The altered regions have a mean ELA energy of {altered_ela_mean:.4f}, compared to {original_ela_mean:.4f} for original regions -- a difference of {abs(altered_ela_mean - original_ela_mean):.4f}. This disparity indicates localized recompression artifacts consistent with digital editing after the recapture process.

Step 3 - Cross-Region Consistency Check:
The original regions exhibit uniform compression characteristics expected from the print-and-recapture pipeline. In contrast, the altered regions ({altered_names}) show discontinuities in edge sharpness and compression patterns that cannot be explained by printing or recapture artifacts alone. The SRM high-frequency response in altered areas further confirms localized post-processing.

Step 4 - Final Determination:
The forensic evidence clearly indicates post-recapture digital tampering targeting the {altered_names} field(s). The ELA and SRM signatures in these regions are inconsistent with the rest of the document, pointing to deliberate modification after the recapture step.

VERDICT: TAMPERED
CONFIDENCE: high"""


def tampered_template_v2(ev: dict) -> str:
    """Tampered variant 2: Emphasizes SRM and specific field alterations."""
    altered = [r for r in ev["regions"] if r["provenance"] == "altered"]
    original = [r for r in ev["regions"] if r["provenance"] == "original"]

    # Build per-region detail strings
    region_details = []
    for r in altered:
        region_details.append(
            f"  - {r['field_name']} [{r['bbox'][0]},{r['bbox'][1]},{r['bbox'][2]},{r['bbox'][3]}]: "
            f"ELA={r['ela_energy']:.4f}, SRM={r['srm_energy']:.4f}, contrast={r['contrast']:.4f}"
        )
    region_str = "\n".join(region_details) if region_details else "  (no detailed regions available)"

    altered_names = ", ".join(r["field_name"] for r in altered) if altered else "unknown"
    altered_srm_mean = sum(r["srm_energy"] for r in altered) / max(len(altered), 1)
    original_srm_mean = sum(r["srm_energy"] for r in original) / max(len(original), 1)

    ocr_snippet = ev.get("ocr_text", "")[:200]
    if ocr_snippet:
        ocr_line = f'The OCR-extracted text includes: "{ocr_snippet}"'
    else:
        ocr_line = "No OCR text was extracted for this card."

    return f"""Step 1 - Document Context:
Analyzing a recaptured photograph of a printed synthetic ID card. This card was digitally generated, physically printed on PVC, and recaptured. Natural rendering imperfections from this pipeline should be disregarded. {ocr_line}

Step 2 - High-Frequency Analysis (SRM):
The SRM noise residual analysis reveals suspicious patterns in {len(altered)} region(s). The manipulated regions show mean SRM energy of {altered_srm_mean:.4f} compared to {original_srm_mean:.4f} in original regions. Detailed measurements for altered regions:
{region_str}

Step 3 - Compression Artifact Analysis (ELA):
Error Level Analysis confirms the SRM findings. The image-level ELA statistics (mean={ev['image_ela_mean']:.4f}, std={ev['image_ela_std']:.4f}) show moderate variance, but the altered fields ({altered_names}) exhibit distinctly elevated ELA energy, indicating these areas were recompressed at a different quality level -- a hallmark of post-recapture digital editing.

Step 4 - Conclusion:
Multiple forensic indicators converge on the same finding: the {altered_names} field(s) have been digitally manipulated after the print-recapture process. The combination of elevated SRM noise and ELA inconsistencies provides strong evidence of targeted post-recapture tampering.

VERDICT: TAMPERED
CONFIDENCE: high"""


def tampered_template_v3(ev: dict) -> str:
    """Tampered variant 3: Focuses on text consistency and edge artifacts."""
    altered = [r for r in ev["regions"] if r["provenance"] == "altered"]
    original = [r for r in ev["regions"] if r["provenance"] == "original"]
    altered_names = ", ".join(r["field_name"] for r in altered) if altered else "unknown"
    n_altered = len(altered)

    altered_ela_mean = sum(r["ela_energy"] for r in altered) / max(len(altered), 1)
    original_ela_mean = sum(r["ela_energy"] for r in original) / max(len(original), 1)

    ocr_snippet = ev.get("ocr_text", "")[:200]
    if ocr_snippet:
        ocr_line = f'Extracted text from the card: "{ocr_snippet}"'
    else:
        ocr_line = "OCR extraction was not available."

    # Confidence level based on ELA difference
    ela_diff = abs(altered_ela_mean - original_ela_mean)
    confidence = "high" if ela_diff > 0.005 else "medium"

    return f"""Step 1 - Visual Inspection Context:
This recaptured ID card image underwent a generate-print-recapture pipeline. Artifacts from synthetic generation, printing on PVC, and camera/scanner recapture are expected and should not be confused with tampering. {ocr_line}

Step 2 - Text and Edge Consistency Analysis:
Examining the {ev['n_regions']} annotated regions reveals that {n_altered} field(s) -- specifically {altered_names} -- show edge artifacts inconsistent with the surrounding document. The boundaries of these regions exhibit sharper or softer transitions than expected from the uniform print-recapture process, suggesting post-recapture digital insertion or modification.

Step 3 - Quantitative Forensic Measurements:
The ELA energy for altered regions averages {altered_ela_mean:.4f} versus {original_ela_mean:.4f} for original regions. The image-level SRM mean is {ev['image_srm_mean']:.4f}. These quantitative measurements corroborate the visual inconsistencies: the altered fields have been subjected to additional JPEG compression cycles characteristic of digital editing tools.

Step 4 - Verdict:
Based on the convergence of edge artifact analysis, ELA compression inconsistencies, and SRM noise patterns, this ID card has undergone post-recapture digital manipulation targeting the {altered_names} region(s).

VERDICT: TAMPERED
CONFIDENCE: {confidence}"""


# ============================================================================
#  BONAFIDE CoT templates (3 variants)
# ============================================================================

def bonafide_template_v1(ev: dict) -> str:
    """Bonafide variant 1: Emphasizes consistency and uniform compression."""
    n_regions = ev["n_regions"]

    ocr_snippet = ev.get("ocr_text", "")[:200]
    if ocr_snippet:
        ocr_line = f'OCR content reads: "{ocr_snippet}"'
    else:
        ocr_line = "OCR text not available for this image."

    # Compute region ELA stats
    if ev["regions"]:
        region_elas = [r["ela_energy"] for r in ev["regions"]]
        ela_range = max(region_elas) - min(region_elas)
        ela_mean_regions = sum(region_elas) / len(region_elas)
    else:
        ela_range = 0.0
        ela_mean_regions = 0.0

    return f"""Step 1 - Initial Assessment:
This is a recaptured photograph of a printed synthetic ID card. The card went through a generate-print-recapture pipeline. The image ELA mean is {ev['image_ela_mean']:.4f} with std {ev['image_ela_std']:.4f}, which falls within normal ranges for recaptured documents. {ocr_line}

Step 2 - Region-Level Forensic Analysis:
{n_regions} annotated regions were analyzed. All regions show consistent rendering with uniform compression artifacts. The per-region ELA energies have a narrow range of {ela_range:.4f} (mean={ela_mean_regions:.4f}), indicating no localized recompression that would suggest editing. All regions appear original.

Step 3 - Recapture Artifact Assessment:
Natural recapture artifacts are present across the entire image, including slight moire patterns and uniform compression characteristics. These are expected from the print-and-recapture pipeline and should be disregarded. No region shows anomalous edge sharpness or compression discontinuities relative to its neighbors.

Step 4 - Final Determination:
The forensic analysis finds no evidence of post-recapture digital tampering. All {n_regions} regions exhibit consistent ELA and SRM signatures. The compression patterns are uniform across the document, consistent with an unmodified recaptured ID card.

VERDICT: BONAFIDE
CONFIDENCE: high"""


def bonafide_template_v2(ev: dict) -> str:
    """Bonafide variant 2: Emphasizes SRM uniformity."""
    n_regions = ev["n_regions"]

    ocr_snippet = ev.get("ocr_text", "")[:200]
    if ocr_snippet:
        ocr_line = f'The OCR-extracted text includes: "{ocr_snippet}"'
    else:
        ocr_line = "No OCR text was extracted for this card."

    if ev["regions"]:
        region_srms = [r["srm_energy"] for r in ev["regions"]]
        srm_range = max(region_srms) - min(region_srms)
        srm_mean_regions = sum(region_srms) / len(region_srms)
    else:
        srm_range = 0.0
        srm_mean_regions = 0.0

    return f"""Step 1 - Document Context:
Analyzing a recaptured ID card photograph from a synthetic generation pipeline. The card was digitally created, printed, and recaptured. Artifacts from this multi-step process are natural and expected. {ocr_line}

Step 2 - High-Frequency Noise Analysis (SRM):
The SRM noise residual analysis across {n_regions} regions shows uniform high-frequency patterns. The per-region SRM energies have a narrow spread of {srm_range:.4f} (mean={srm_mean_regions:.4f}), consistent with a single compression history. No region exhibits the elevated SRM noise that would indicate post-recapture manipulation.

Step 3 - Compression Consistency (ELA):
The Error Level Analysis confirms uniform compression across the document. Image-level ELA (mean={ev['image_ela_mean']:.4f}, std={ev['image_ela_std']:.4f}) is consistent with a single JPEG compression cycle after recapture. No localized ELA hotspots were detected that would suggest digital editing of individual fields.

Step 4 - Conclusion:
Both SRM and ELA analyses confirm that this recaptured ID card has not been subjected to post-recapture digital manipulation. The observed artifacts are entirely attributable to the expected generate-print-recapture pipeline. All regions appear original.

VERDICT: BONAFIDE
CONFIDENCE: high"""


def bonafide_template_v3(ev: dict) -> str:
    """Bonafide variant 3: Focuses on text and edge consistency."""
    n_regions = ev["n_regions"]

    ocr_snippet = ev.get("ocr_text", "")[:200]
    if ocr_snippet:
        ocr_line = f'Extracted text from the card: "{ocr_snippet}"'
    else:
        ocr_line = "OCR extraction was not available."

    field_names = [r["field_name"] for r in ev["regions"]]
    field_list = ", ".join(field_names) if field_names else "no annotated fields"

    return f"""Step 1 - Visual Inspection Context:
This image is a recaptured photograph of a synthetic PVC ID card. The generate-print-recapture pipeline introduces predictable artifacts (moire, slight blur, uniform compression) that must not be confused with tampering. {ocr_line}

Step 2 - Text and Edge Consistency Analysis:
All {n_regions} annotated regions ({field_list}) show consistent edge characteristics. Text fields have uniform rendering quality, with no abrupt transitions in sharpness, font weight, or compression level that would indicate digital modification. The edges of all fields blend naturally with the card background.

Step 3 - Quantitative Verification:
Image-level ELA mean={ev['image_ela_mean']:.4f} (std={ev['image_ela_std']:.4f}), SRM mean={ev['image_srm_mean']:.4f}. Per-region measurements confirm that no field deviates significantly from the image-level baselines. The contrast ratios across regions are consistent with natural printing variations.

Step 4 - Verdict:
No evidence of post-recapture digital tampering was found. The document exhibits uniform forensic signatures across all regions, consistent with a bonafide recaptured synthetic ID card.

VERDICT: BONAFIDE
CONFIDENCE: high"""


# ============================================================================
#  Main
# ============================================================================

TAMPERED_TEMPLATES = [tampered_template_v1, tampered_template_v2, tampered_template_v3]
BONAFIDE_TEMPLATES = [bonafide_template_v1, bonafide_template_v2, bonafide_template_v3]


def main():
    import argparse
    ap = argparse.ArgumentParser()
    data = os.environ.get("TAMPERLENS_DATA", "data")
    ap.add_argument("--fantasyid-dir", default=os.path.join(data, "FantasyID"))
    args = ap.parse_args()
    fantasyid_root = args.fantasyid_dir

    evidence_path = os.path.join(fantasyid_root, "evidence_cache.json")
    output_path = os.path.join(fantasyid_root, "cot_annotations.json")

    if not os.path.isfile(evidence_path):
        print(f"ERROR: {evidence_path} not found. Run Phase 1 first.")
        sys.exit(1)

    with open(evidence_path, "r") as f:
        evidence_cache = json.load(f)
    print(f"Loaded evidence_cache.json: {len(evidence_cache)} entries")

    # Filter to training images only
    train_keys = [k for k in evidence_cache.keys() if k.startswith("train/")]
    print(f"Training images: {len(train_keys)}")

    cot_annotations = {}
    tampered_count = 0
    bonafide_count = 0

    for i, img_path in enumerate(train_keys):
        ev = evidence_cache[img_path]

        if ev["is_attack"]:
            # Pick template variant (rotate through 3 variants)
            template_fn = TAMPERED_TEMPLATES[i % 3]
            cot_text = template_fn(ev)
            tampered_count += 1
        else:
            template_fn = BONAFIDE_TEMPLATES[i % 3]
            cot_text = template_fn(ev)
            bonafide_count += 1

        cot_annotations[img_path] = cot_text

    print(f"\nGenerated CoT annotations:")
    print(f"  Tampered: {tampered_count}")
    print(f"  Bonafide: {bonafide_count}")
    print(f"  Total: {len(cot_annotations)}")

    # Save
    with open(output_path, "w") as f:
        json.dump(cot_annotations, f, indent=1)
    print(f"\nSaved to {output_path} ({os.path.getsize(output_path) / 1024:.0f} KB)")

    # Print a sample
    sample_key = train_keys[0]
    print(f"\n--- Sample CoT ({sample_key}) ---")
    print(cot_annotations[sample_key][:500])
    print("...")


if __name__ == "__main__":
    main()
