#!/usr/bin/env python3
"""
FantasyID OCR Cache Extraction Pipeline
========================================

Pre-processes the FantasyID dataset to build an OCR cache JSON consumed by
the trimodal forgery detector's ``_get_ocr_tokens`` method.

Strategy 1 (primary):  Extract text + bounding boxes from the per-image
    JSON annotations that already ship with FantasyID.  Each annotated region
    carries ``val`` (text content), ``shape_attributes`` (bounding box), and
    ``language``.

Strategy 2 (fallback): For images whose JSON annotations yield no text
    (or have no companion JSON at all), run a live OCR engine.  We probe
    easyocr → paddleocr in that order and use whichever is available, with
    multilingual support.

Output format (``FantasyID/ocr_cache.json``):
    {
        "train/attack/digital_2/scan/french-114_03.jpg": {
            "text": "DAVID Gabriel, Étienne DAVID-MORIN 08 12 1989 ...",
            "boxes": [[0.32, 0.22, 0.10, 0.06], ...],
            "languages": ["english", "other", ...],
            "source": "json"          # or "ocr" or "ocr_fallback_empty"
        },
        ...
    }

Boxes are [x, y, w, h] normalised to [0, 1] relative to the *cropped*
image dimensions.

This cache is an input to the training-data builders
(generate_fantasyid_evidence.py / generate_fantasyid_cot_jsonl.py).

Usage:
    # Full extraction (all splits):
    python extract_ocr_cache.py --fantasyid-root data/FantasyID

    # Specific split only:
    python extract_ocr_cache.py --split train

    # Skip OCR fallback (JSON-only, much faster):
    python extract_ocr_cache.py --no-ocr-fallback

    # Verify an existing cache:
    python extract_ocr_cache.py --verify-only

Author: Sachin Chaudhary
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
#  Constants
# ---------------------------------------------------------------------------
FANTASYID_ROOT = os.path.join(os.environ.get("TAMPERLENS_DATA", "data"),
                              "FantasyID")

# Languages supported by our OCR fallback
EASYOCR_LANGS = ["en", "ar", "fr", "ru", "pt", "tr", "uk", "fa", "ch_sim"]


# ============================================================================
#  CSV loading
# ============================================================================

def load_csv_records(csv_path: str) -> List[Dict[str, Any]]:
    """Load a FantasyID CSV.  Returns list of dicts with keys:
    ``path`` (str), ``is_attack`` (bool), ``attack_type`` (str).
    """
    records = []
    if not os.path.isfile(csv_path):
        return records
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            row["is_attack"] = row["is_attack"].strip().lower() == "true"
            records.append(row)
    return records


def gather_all_image_paths(root: str) -> List[str]:
    """Collect every relative image path from train.csv and test.csv.

    Also walks the filesystem for any .jpg/.png files not listed in the CSVs
    (edge case safety net).
    """
    csv_paths_set: set = set()
    for csv_name in ("train.csv", "test.csv", "val.csv"):
        csv_file = os.path.join(root, csv_name)
        for rec in load_csv_records(csv_file):
            csv_paths_set.add(rec["path"])

    # Walk the directory tree for any images missed by the CSVs
    walked: set = set()
    for dirpath, _, filenames in os.walk(root):
        for fn in filenames:
            if fn.lower().endswith((".jpg", ".jpeg", ".png")):
                abs_path = os.path.join(dirpath, fn)
                rel_path = os.path.relpath(abs_path, root)
                walked.add(rel_path)

    all_paths = sorted(csv_paths_set | walked)
    return all_paths


def gather_csv_image_paths(root: str, split: Optional[str] = None) -> List[str]:
    """Collect image paths from the specified split CSV(s).

    Parameters
    ----------
    root : str
        FantasyID root directory.
    split : str or None
        ``"train"``, ``"test"``, or None (both).
    """
    paths: List[str] = []
    csvs = []
    if split is None or split == "train":
        csvs.append("train.csv")
    if split is None or split == "test":
        csvs.append("test.csv")
    if split is None or split == "val":
        csvs.append("val.csv")
    # If no split specified, include all
    if split is None:
        csvs = ["train.csv", "test.csv", "val.csv"]

    for csv_name in csvs:
        csv_file = os.path.join(root, csv_name)
        for rec in load_csv_records(csv_file):
            paths.append(rec["path"])
    return paths


# ============================================================================
#  JSON annotation parsing  (Strategy 1)
# ============================================================================

def _derive_json_path(img_abs_path: str) -> str:
    """Replace .jpg/.png extension with .json."""
    base, _ = os.path.splitext(img_abs_path)
    return base + ".json"


def _get_image_dimensions_from_json(annotation: Dict) -> Tuple[Optional[int], Optional[int]]:
    """Try to extract image width/height from the JSON cropping_info.

    FantasyID uses two key names depending on the subset:
      - ``cropping_info``
      - ``cropping_info-altered-recaptured``
    """
    for key in ("cropping_info", "cropping_info-altered-recaptured"):
        crop = annotation.get(key, {})
        w = crop.get("resulted_cropped_image_width")
        h = crop.get("resulted_cropped_image_height")
        if w is not None and h is not None:
            return int(w), int(h)
    return None, None


def _get_image_dimensions(img_abs_path: str, annotation: Optional[Dict]) -> Tuple[int, int]:
    """Get image dimensions — first from JSON metadata, then by opening the image."""
    if annotation is not None:
        w, h = _get_image_dimensions_from_json(annotation)
        if w is not None and h is not None:
            return w, h

    # Fallback: open image to read dimensions
    try:
        from PIL import Image
        img = Image.open(img_abs_path)
        return img.size  # (width, height)
    except Exception:
        pass

    # Last resort: use cv2
    try:
        import cv2
        img = cv2.imread(img_abs_path)
        if img is not None:
            h, w = img.shape[:2]
            return w, h
    except Exception:
        pass

    # Cannot determine — return a safe default
    return 1, 1


def extract_from_json(
    annotation: Dict,
    img_w: int,
    img_h: int,
) -> Tuple[str, List[List[float]], List[str]]:
    """Extract OCR text, normalised bounding boxes, and language tags
    from a FantasyID JSON annotation.

    Returns
    -------
    text : str
        Concatenation of all ``val`` fields (space-separated).
    boxes : list of [x, y, w, h] normalised to [0, 1].
    languages : list of str
        Per-region language tags (e.g. ``"english"``, ``"arabic"``).
    """
    text_parts: List[str] = []
    boxes: List[List[float]] = []
    languages: List[str] = []

    for region in annotation.get("regions", []):
        ra = region.get("region_attributes", {})
        sa = region.get("shape_attributes", {})

        # Skip non-rect shapes
        if sa.get("name") != "rect":
            continue

        # Skip face regions (no text content)
        field_name = ra.get("field_name", "")
        if field_name.lower() == "face":
            continue

        # Collect text from the ``val`` field
        val = ra.get("val", "").strip()

        # For altered regions that don't have ``val``, use new_value if present
        # (this captures what the *forged* text says on the card)
        if not val:
            new_val = ra.get("new_value", "").strip()
            org_val = ra.get("org_value", "").strip()
            # Prefer new_value (what's actually visible on the forged card)
            val = new_val if new_val else org_val

        if not val:
            continue

        # Extract and normalise bounding box
        x = sa.get("x", 0)
        y = sa.get("y", 0)
        w = sa.get("width", 0)
        h = sa.get("height", 0)

        nx = x / max(img_w, 1)
        ny = y / max(img_h, 1)
        nw = w / max(img_w, 1)
        nh = h / max(img_h, 1)

        # Clamp to [0, 1]
        nx = max(0.0, min(1.0, nx))
        ny = max(0.0, min(1.0, ny))
        nw = max(0.0, min(1.0 - nx, nw))
        nh = max(0.0, min(1.0 - ny, nh))

        text_parts.append(val)
        boxes.append([round(nx, 6), round(ny, 6), round(nw, 6), round(nh, 6)])
        languages.append(ra.get("language", "unknown"))

    text = " ".join(text_parts)
    return text, boxes, languages


# ============================================================================
#  OCR fallback  (Strategy 2)
# ============================================================================

_ocr_reader = None
_ocr_backend = None


def _init_ocr_engine() -> Optional[str]:
    """Lazily initialise an OCR engine.  Returns the backend name or None."""
    global _ocr_reader, _ocr_backend

    if _ocr_reader is not None:
        return _ocr_backend

    # Try EasyOCR first — with progressively smaller language lists
    # (some combinations are incompatible, e.g. ch_sim with ar)
    easyocr_lang_attempts = [
        ["en", "ar", "fr", "ru", "pt", "tr", "uk", "fa"],  # no Chinese
        ["en", "ar", "fr"],                                  # minimal multilingual
        ["en", "ch_sim"],                                    # English + Chinese
        ["en"],                                              # English only
    ]
    try:
        import easyocr
        for lang_list in easyocr_lang_attempts:
            try:
                _ocr_reader = easyocr.Reader(
                    lang_list,
                    gpu=True,
                    verbose=False,
                )
                _ocr_backend = "easyocr"
                print(f"[OCR] Initialised EasyOCR with languages: {lang_list}")
                return _ocr_backend
            except Exception as e:
                print(f"[OCR] EasyOCR attempt with {lang_list} failed: {e}")
                continue
    except ImportError:
        print("[OCR] EasyOCR not installed.")

    # Try PaddleOCR
    try:
        from paddleocr import PaddleOCR
        # PaddleOCR API varies across versions; try without show_log first
        try:
            _ocr_reader = PaddleOCR(
                use_angle_cls=True,
                lang="en",
            )
        except TypeError:
            _ocr_reader = PaddleOCR(lang="en")
        _ocr_backend = "paddleocr"
        print("[OCR] Initialised PaddleOCR (lang=en)")
        return _ocr_backend
    except ImportError:
        print("[OCR] PaddleOCR not installed.")
    except Exception as e:
        print(f"[OCR] PaddleOCR init failed: {e}")

    print("[OCR] WARNING: No OCR backend available. Fallback will produce empty text.")
    return None


def run_ocr_on_image(
    img_abs_path: str,
    img_w: int,
    img_h: int,
) -> Tuple[str, List[List[float]], List[str]]:
    """Run OCR on a single image and return (text, boxes, languages).

    Bounding boxes are normalised to [0, 1].
    """
    backend = _init_ocr_engine()
    if backend is None or _ocr_reader is None:
        return "", [], []

    text_parts: List[str] = []
    boxes: List[List[float]] = []
    languages: List[str] = []

    try:
        if backend == "easyocr":
            results = _ocr_reader.readtext(img_abs_path)
            # results: list of (bbox_points, text, confidence)
            for (bbox_pts, text, conf) in results:
                if not text.strip():
                    continue
                # bbox_pts is [[x1,y1],[x2,y2],[x3,y3],[x4,y4]]
                xs = [p[0] for p in bbox_pts]
                ys = [p[1] for p in bbox_pts]
                x_min, x_max = min(xs), max(xs)
                y_min, y_max = min(ys), max(ys)

                nx = x_min / max(img_w, 1)
                ny = y_min / max(img_h, 1)
                nw = (x_max - x_min) / max(img_w, 1)
                nh = (y_max - y_min) / max(img_h, 1)

                nx = max(0.0, min(1.0, nx))
                ny = max(0.0, min(1.0, ny))
                nw = max(0.0, min(1.0 - nx, nw))
                nh = max(0.0, min(1.0 - ny, nh))

                text_parts.append(text.strip())
                boxes.append([round(nx, 6), round(ny, 6), round(nw, 6), round(nh, 6)])
                languages.append("ocr_detected")

        elif backend == "paddleocr":
            result = _ocr_reader.ocr(img_abs_path, cls=True)
            if result and result[0]:
                for line in result[0]:
                    bbox_pts, (text, conf) = line[0], line[1]
                    if not text.strip():
                        continue
                    xs = [p[0] for p in bbox_pts]
                    ys = [p[1] for p in bbox_pts]
                    x_min, x_max = min(xs), max(xs)
                    y_min, y_max = min(ys), max(ys)

                    nx = x_min / max(img_w, 1)
                    ny = y_min / max(img_h, 1)
                    nw = (x_max - x_min) / max(img_w, 1)
                    nh = (y_max - y_min) / max(img_h, 1)

                    nx = max(0.0, min(1.0, nx))
                    ny = max(0.0, min(1.0, ny))
                    nw = max(0.0, min(1.0 - nx, nw))
                    nh = max(0.0, min(1.0 - ny, nh))

                    text_parts.append(text.strip())
                    boxes.append([round(nx, 6), round(ny, 6), round(nw, 6), round(nh, 6)])
                    languages.append("ocr_detected")

    except Exception as e:
        print(f"[OCR] Error processing {img_abs_path}: {e}")

    text = " ".join(text_parts)
    return text, boxes, languages


# ============================================================================
#  Main extraction loop
# ============================================================================

def extract_ocr_cache(
    root: str,
    split: Optional[str] = None,
    use_ocr_fallback: bool = True,
    walk_filesystem: bool = True,
) -> Dict[str, Dict[str, Any]]:
    """Build the OCR cache dict for the FantasyID dataset.

    Parameters
    ----------
    root : str
        FantasyID root directory.
    split : str or None
        Restrict to ``"train"`` or ``"test"``; None means all.
    use_ocr_fallback : bool
        If True, run live OCR on images that lack JSON text annotations.
    walk_filesystem : bool
        If True, also walk the filesystem for images not listed in any CSV.

    Returns
    -------
    dict
        Mapping relative_path → {text, boxes, languages, source}.
    """
    # Gather image paths
    if walk_filesystem and split is None:
        image_paths = gather_all_image_paths(root)
    else:
        image_paths = gather_csv_image_paths(root, split)

    total = len(image_paths)
    print(f"\n{'='*70}")
    print(f"  FantasyID OCR Cache Extraction")
    print(f"  Root:   {root}")
    print(f"  Split:  {split or 'all'}")
    print(f"  Images: {total}")
    print(f"  OCR fallback: {'enabled' if use_ocr_fallback else 'disabled'}")
    print(f"{'='*70}\n")

    ocr_cache: Dict[str, Dict[str, Any]] = {}

    # Counters
    n_json_text = 0
    n_json_no_text = 0
    n_no_json = 0
    n_ocr_success = 0
    n_ocr_empty = 0
    n_errors = 0
    lang_counter: Counter = Counter()
    source_counter: Counter = Counter()

    t0 = time.time()

    for i, rel_path in enumerate(image_paths):
        abs_img = os.path.join(root, rel_path)
        abs_json = _derive_json_path(abs_img)

        # Progress reporting
        if (i + 1) % 200 == 0 or (i + 1) == total:
            elapsed = time.time() - t0
            rate = (i + 1) / max(elapsed, 0.001)
            eta = (total - i - 1) / max(rate, 0.001)
            print(
                f"  [{i+1:>{len(str(total))}}/{total}]  "
                f"json_text={n_json_text}  ocr={n_ocr_success}  "
                f"empty={n_json_no_text + n_ocr_empty}  "
                f"err={n_errors}  "
                f"({rate:.1f} img/s, ETA {eta:.0f}s)"
            )

        # ------ Strategy 1: JSON annotation ------
        annotation = None
        if os.path.isfile(abs_json):
            try:
                with open(abs_json, encoding="utf-8") as f:
                    annotation = json.load(f)
            except (json.JSONDecodeError, OSError) as e:
                print(f"  [WARN] Bad JSON: {abs_json}: {e}")
                n_errors += 1

        # Get image dimensions
        img_w, img_h = _get_image_dimensions(abs_img, annotation)

        if annotation is not None:
            text, boxes, languages = extract_from_json(annotation, img_w, img_h)
            if text.strip():
                ocr_cache[rel_path] = {
                    "text": text,
                    "boxes": boxes,
                    "languages": languages,
                    "source": "json",
                }
                n_json_text += 1
                for lang in languages:
                    lang_counter[lang] += 1
                source_counter["json"] += 1
                continue
            else:
                n_json_no_text += 1
        else:
            n_no_json += 1

        # ------ Strategy 2: OCR fallback ------
        if use_ocr_fallback:
            text, boxes, languages = run_ocr_on_image(abs_img, img_w, img_h)
            if text.strip():
                ocr_cache[rel_path] = {
                    "text": text,
                    "boxes": boxes,
                    "languages": languages,
                    "source": "ocr",
                }
                n_ocr_success += 1
                source_counter["ocr"] += 1
                for lang in languages:
                    lang_counter[lang] += 1
                continue

        # No text extracted at all — store empty entry so the cache
        # is complete (every image has a key).
        n_ocr_empty += 1
        source_counter["empty"] += 1
        ocr_cache[rel_path] = {
            "text": "",
            "boxes": [],
            "languages": [],
            "source": "ocr_fallback_empty" if use_ocr_fallback else "json_empty",
        }

    elapsed = time.time() - t0

    # ------ Print statistics ------
    print(f"\n{'='*70}")
    print(f"  Extraction complete in {elapsed:.1f}s")
    print(f"{'='*70}")
    print(f"  Total images processed:     {total}")
    print(f"  JSON text extracted:         {n_json_text}")
    print(f"  JSON present but no text:    {n_json_no_text}")
    print(f"  No companion JSON:           {n_no_json}")
    print(f"  OCR fallback succeeded:      {n_ocr_success}")
    print(f"  No text (empty):             {n_ocr_empty}")
    print(f"  JSON/parse errors:           {n_errors}")
    print(f"\n  Source distribution:")
    for src, cnt in source_counter.most_common():
        print(f"    {src:25s}  {cnt:>6d}")
    print(f"\n  Language distribution:")
    for lang, cnt in lang_counter.most_common():
        print(f"    {lang:25s}  {cnt:>6d}")
    print()

    return ocr_cache


# ============================================================================
#  Verification
# ============================================================================

def verify_ocr_cache(
    cache_path: str,
    root: str,
) -> bool:
    """Load and verify the OCR cache against the FantasyID CSVs.

    Checks:
      1. Every train/test image has an entry in the cache.
      2. Attack samples with text-related attack types have non-empty text.
      3. All bounding boxes are within [0, 1].
    """
    print(f"\n{'='*70}")
    print(f"  OCR Cache Verification")
    print(f"  Cache: {cache_path}")
    print(f"{'='*70}\n")

    if not os.path.isfile(cache_path):
        print("  ERROR: Cache file not found!")
        return False

    with open(cache_path, encoding="utf-8") as f:
        cache = json.load(f)

    print(f"  Cache entries: {len(cache)}")

    # Load all CSV records
    all_records: List[Dict[str, Any]] = []
    for csv_name in ("train.csv", "test.csv"):
        csv_file = os.path.join(root, csv_name)
        all_records.extend(load_csv_records(csv_file))

    csv_paths = {rec["path"] for rec in all_records}
    cache_keys = set(cache.keys())

    # Check 1: Coverage
    missing = csv_paths - cache_keys
    extra = cache_keys - csv_paths
    print(f"  CSV images:          {len(csv_paths)}")
    print(f"  Cache entries:       {len(cache_keys)}")
    print(f"  Missing from cache:  {len(missing)}")
    if missing:
        for p in sorted(missing)[:10]:
            print(f"    MISSING: {p}")
        if len(missing) > 10:
            print(f"    ... and {len(missing) - 10} more")
    print(f"  Extra in cache:      {len(extra)}")

    # Check 2: Attack samples with face_text attack should have text
    text_attack_types = {"face_text", "text"}
    n_attack_with_text = 0
    n_attack_missing_text = 0
    attack_missing_examples: List[str] = []
    for rec in all_records:
        if not rec["is_attack"]:
            continue
        attack_type = rec.get("attack_type", "")
        if attack_type not in text_attack_types:
            continue
        path = rec["path"]
        entry = cache.get(path, {})
        if entry.get("text", "").strip():
            n_attack_with_text += 1
        else:
            n_attack_missing_text += 1
            if len(attack_missing_examples) < 5:
                attack_missing_examples.append(path)

    print(f"\n  Text-attack samples with text:    {n_attack_with_text}")
    print(f"  Text-attack samples WITHOUT text: {n_attack_missing_text}")
    if attack_missing_examples:
        for p in attack_missing_examples:
            print(f"    MISSING TEXT: {p}")

    # Check 3: Bounding box validity
    n_bad_boxes = 0
    bad_box_examples: List[str] = []
    for path, entry in cache.items():
        for box in entry.get("boxes", []):
            if len(box) != 4:
                n_bad_boxes += 1
                if len(bad_box_examples) < 5:
                    bad_box_examples.append(f"{path}: bad length {len(box)}")
                continue
            x, y, w, h = box
            if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0 and
                    0.0 <= w <= 1.0 and 0.0 <= h <= 1.0 and
                    x + w <= 1.001 and y + h <= 1.001):
                n_bad_boxes += 1
                if len(bad_box_examples) < 5:
                    bad_box_examples.append(f"{path}: {box}")

    print(f"\n  Bounding boxes out of [0,1]:  {n_bad_boxes}")
    if bad_box_examples:
        for ex in bad_box_examples:
            print(f"    BAD BOX: {ex}")

    # Check 4: Source distribution
    source_counts: Counter = Counter()
    for entry in cache.values():
        source_counts[entry.get("source", "unknown")] += 1
    print(f"\n  Source distribution in cache:")
    for src, cnt in source_counts.most_common():
        print(f"    {src:25s}  {cnt:>6d}")

    # Check 5: Text length statistics
    text_lengths = [len(entry.get("text", "")) for entry in cache.values()]
    non_empty = [l for l in text_lengths if l > 0]
    print(f"\n  Text length stats:")
    print(f"    Non-empty entries:  {len(non_empty)} / {len(text_lengths)}")
    if non_empty:
        print(f"    Mean length:        {sum(non_empty) / len(non_empty):.1f} chars")
        print(f"    Min length:         {min(non_empty)} chars")
        print(f"    Max length:         {max(non_empty)} chars")

    # Verdict
    all_ok = (len(missing) == 0 and n_bad_boxes == 0)
    print(f"\n  {'PASS' if all_ok else 'ISSUES FOUND'}")
    print(f"{'='*70}\n")
    return all_ok


# ============================================================================
#  CLI
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Build OCR cache for the FantasyID dataset.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--fantasyid-root",
        type=str,
        default=FANTASYID_ROOT,
        help="Root directory of the FantasyID dataset.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output path for the OCR cache JSON. Default: <root>/ocr_cache.json",
    )
    parser.add_argument(
        "--split",
        type=str,
        default=None,
        choices=["train", "test", "val"],
        help="Process only this split. Default: all splits.",
    )
    parser.add_argument(
        "--no-ocr-fallback",
        action="store_true",
        help="Skip live OCR fallback (JSON extraction only — much faster).",
    )
    parser.add_argument(
        "--no-walk",
        action="store_true",
        help="Only process images listed in CSVs (skip filesystem walk).",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Only verify an existing cache; do not extract.",
    )
    parser.add_argument(
        "--merge",
        action="store_true",
        help="Merge into an existing cache (don't overwrite entries).",
    )

    args = parser.parse_args()

    root = args.fantasyid_root
    output = args.output or os.path.join(root, "ocr_cache.json")

    # ---- Verify-only mode ----
    if args.verify_only:
        ok = verify_ocr_cache(output, root)
        sys.exit(0 if ok else 1)

    # ---- Extraction ----
    cache = extract_ocr_cache(
        root=root,
        split=args.split,
        use_ocr_fallback=not args.no_ocr_fallback,
        walk_filesystem=not args.no_walk,
    )

    # ---- Merge mode ----
    if args.merge and os.path.isfile(output):
        print(f"  Merging with existing cache: {output}")
        with open(output, encoding="utf-8") as f:
            existing = json.load(f)
        # Only add new entries (don't overwrite existing ones)
        for k, v in cache.items():
            if k not in existing:
                existing[k] = v
        cache = existing
        print(f"  Merged cache size: {len(cache)}")

    # ---- Save ----
    print(f"  Saving OCR cache to: {output}")
    with open(output, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=2)
    file_size_mb = os.path.getsize(output) / (1024 * 1024)
    print(f"  Saved ({file_size_mb:.2f} MB, {len(cache)} entries)")

    # ---- Verify ----
    print("\n  Running verification on freshly built cache...")
    verify_ocr_cache(output, root)


if __name__ == "__main__":
    main()
