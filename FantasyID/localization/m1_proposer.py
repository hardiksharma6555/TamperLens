"""
M1 - Deterministic slot proposer.

For an input ID-card image, emits candidate region bboxes:
  - face slots (primary + ghost) via mediapipe FaceDetection, or the OpenCV
    Haar cascade when mediapipe is not installed
  - text-line slots via EasyOCR, or an OpenCV morphological text-line
    detector when EasyOCR is not installed / cannot load its models
  - year-slice sub-bboxes carved out of date lines by char-position regex

Each candidate is {bbox: [x,y,w,h], slot_type: str, text: str, conf: float}.

Backends can be forced with the environment variables
  TAMPERLENS_OCR  = auto | easyocr | cv
  TAMPERLENS_FACE = auto | mediapipe | haar
Backend failures are recorded in meta["errors"]; the proposer then falls back
to the OpenCV backend instead of returning error records.

Does NOT use ground truth. Pure image -> bboxes.
"""
import re
import os
import cv2
import numpy as np
from typing import List, Dict, Any

# ----------------------------------------------------------------- field regex
_DATE_RE = re.compile(
    r"""
    \b
    (?:(\d{1,2})[ ./-])           # day
    (?:(\d{1,2}|[A-Za-z]{3,9})[ ./-])  # month (numeric or short name)
    (\d{2,4})                     # year
    \b
""", re.X)

_YEAR_RE = re.compile(r"\b(\d{2,4})\b")

_NAME_HINTS = {
    "name",
    "given",
    "first",
    "surname",
    "last",
    "prenom",
    "prénom",
    "имя",
    "фамилия",
    "नाम",
    "نام",
    "姓",
    "名",
}
_DOB_HINTS = {
    "birth",
    "dob",
    "born",
    "naissance",
    "geboren",
    "рожд",
    "जन्म",
    "تاريخ التولد",
    "出生",
}
_DOI_HINTS = {
    "issue",
    "issued",
    "delivr",
    "issu",
    "выда",
    "जारी",
    "اصدار",
}
_DOE_HINTS = {
    "exp",
    "expir",
    "valid",
    "vencimento",
    "до",
    "समाप्ति",
    "انقضاء",
    "expiry",
}
_ADDRESS_HINTS = {
    "addr", "address", "street", "ave", "lane", "road", "rua", "адрес"
}
_CITY_HINTS = {"city", "state", "ville", "ciudad", "город"}


def _classify_line(text: str) -> str:
    t = text.lower()
    # Headers above the value matter; we classify the LINE itself
    if any(h in t for h in _DOB_HINTS): return "dob_header"
    if any(h in t for h in _DOE_HINTS): return "doe_header"
    if any(h in t for h in _DOI_HINTS): return "doi_header"
    if any(h in t for h in _ADDRESS_HINTS): return "address_header"
    if any(h in t for h in _CITY_HINTS): return "city_header"
    if any(h in t for h in _NAME_HINTS): return "name_header"
    # Value lines: detect dates by regex
    if _DATE_RE.search(text):
        return "date_value"
    return "text_value"


# ----------------------------------------------------------------- ocr loader
_OCR = None


def _ocr_singleton():
    global _OCR
    if _OCR is None:
        import easyocr
        # English-only reader: covers the Latin transliterations on every FID
        # card. EasyOCR cannot combine Latin + Cyrillic + Arabic + Devanagari
        # in one reader.
        _OCR = easyocr.Reader(['en'], gpu=False, verbose=False)
    return _OCR


# ----------------------------------------------------------------- face detector
_FACE = None
_HAAR = None


def _face_singleton():
    global _FACE
    if _FACE is None:
        import mediapipe as mp
        _FACE = mp.solutions.face_detection.FaceDetection(
            model_selection=1, min_detection_confidence=0.3)
    return _FACE


def _haar_singleton():
    global _HAAR
    if _HAAR is None:
        path = os.path.join(cv2.data.haarcascades,
                            "haarcascade_frontalface_default.xml")
        _HAAR = cv2.CascadeClassifier(path)
        if _HAAR.empty():
            raise RuntimeError(f"could not load Haar cascade from {path}")
    return _HAAR


def _faces_mediapipe(img, W, H):
    faces = []
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    res = _face_singleton().process(rgb)
    if res.detections:
        for d in res.detections:
            r = d.location_data.relative_bounding_box
            fx, fy, fw, fh = r.xmin * W, r.ymin * H, r.width * W, r.height * H
            faces.append((fx, fy, fw, fh, float(d.score[0])))
    return faces


def _faces_haar(img, W, H):
    gray = cv2.equalizeHist(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    min_side = max(24, int(0.05 * min(W, H)))
    rects = _haar_singleton().detectMultiScale(gray,
                                               scaleFactor=1.15,
                                               minNeighbors=4,
                                               minSize=(min_side, min_side))
    return [(float(x), float(y), float(w), float(h), 0.5)
            for (x, y, w, h) in (rects if len(rects) else [])]


def _detect_faces(img, W, H, backend, errors):
    raw = None
    if backend in ("auto", "mediapipe"):
        try:
            raw = _faces_mediapipe(img, W, H)
        except Exception as e:
            errors.append(f"face/mediapipe: {e}")
            if backend == "mediapipe":
                raw = []
    if raw is None:
        try:
            raw = _faces_haar(img, W, H)
        except Exception as e:
            errors.append(f"face/haar: {e}")
            raw = []
    faces = []
    for fx, fy, fw, fh, conf in raw:
        # dilate 1.2x to better match FantasyID square-face GT
        cx, cy = fx + fw / 2, fy + fh / 2
        fw, fh = fw * 1.2, fh * 1.2
        fx, fy = max(0, cx - fw / 2), max(0, cy - fh / 2)
        fw, fh = min(W - fx, fw), min(H - fy, fh)
        if fw <= 1 or fh <= 1:
            continue
        faces.append({
            "bbox": _xywh_from_xyxy(fx, fy, fx + fw, fy + fh),
            "conf": conf,
        })
    return faces


def _detect_text(img, backend, errors):
    """Return [(xywh, text, conf)] from EasyOCR or the OpenCV fallback."""
    if backend in ("auto", "easyocr"):
        try:
            ocr = _ocr_singleton()
            out = []
            for poly, text, conf in ocr.readtext(img):
                out.append((_norm_to_pixel(poly, 0, 0), text, float(conf)))
            return out, "easyocr"
        except Exception as e:
            errors.append(f"text/easyocr: {e}")
            if backend == "easyocr":
                return [], "none"
    from bmvc_v4.tamperlens.region_features import detect_text_lines_cv
    boxes = detect_text_lines_cv(img)
    return [(_xywh_from_xyxy(*b), "", 0.5) for b in boxes], "cv"


# ----------------------------------------------------------------- bbox helpers
def _xywh_from_xyxy(x0, y0, x1, y1):
    return [int(x0), int(y0), int(x1 - x0), int(y1 - y0)]


def _norm_to_pixel(box, W, H):
    """easyocr returns 4-point polygon in pixel coords; convert to xywh."""
    xs = [p[0] for p in box]
    ys = [p[1] for p in box]
    x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
    return _xywh_from_xyxy(x0, y0, x1, y1)


# ----------------------------------------------------------------- year carving
def carve_year_subbox(line_text: str,
                      line_box_xywh,
                      text_chars: List[str] = None):
    """
    Given a date-value line like '10-25-43' or '29 Apr 2034', return the sub-bbox
    of the YEAR token using proportional character-position estimation.
    """
    m = _DATE_RE.search(line_text)
    if not m:
        return None
    year_token = m.group(3)
    span = m.span(3)  # (start_char, end_char) in line_text
    if len(line_text) == 0:
        return None
    x, y, w, h = line_box_xywh
    char_w = w / max(1, len(line_text))
    sub_x = int(x + char_w * span[0])
    sub_w = int(char_w * (span[1] - span[0]))
    return [sub_x, y, sub_w, h], year_token


# ----------------------------------------------------------------- main propose
def propose_from_array(img,
                       text_backend: str = None,
                       face_backend: str = None) -> Dict[str, Any]:
    """Run M1 on a BGR image array. See propose()."""
    text_backend = (text_backend or os.environ.get("TAMPERLENS_OCR", "auto"))
    face_backend = (face_backend or os.environ.get("TAMPERLENS_FACE", "auto"))
    H, W = img.shape[:2]
    errors: List[str] = []

    faces = _detect_faces(img, W, H, face_backend, errors)

    text_lines = []
    year_slices = []
    detections, used = _detect_text(img, text_backend, errors)
    for xywh, text, conf in detections:
        slot_type = _classify_line(text) if text else "text_value"
        text_lines.append({
            "bbox": xywh,
            "text": text,
            "conf": conf,
            "slot_type": slot_type,
        })
        # if this is a date value, carve year sub-bbox
        if slot_type == "date_value":
            carved = carve_year_subbox(text, xywh)
            if carved is not None:
                sub_bbox, year_token = carved
                year_slices.append({
                    "bbox": sub_bbox,
                    "text": year_token,
                    "parent_line_idx": len(text_lines) - 1,
                    "year_token": year_token,
                })

    return {
        "faces": faces,
        "text_lines": text_lines,
        "year_slices": year_slices,
        "meta": {
            "W": W,
            "H": H,
            "text_backend": used,
            "errors": errors,
        },
    }


def propose(image_path: str) -> Dict[str, Any]:
    """
    Run M1 on one image. Returns dict with:
      - faces: [{bbox, conf}]
      - text_lines: [{bbox, text, conf, slot_type}]
      - year_slices: [{bbox, text, parent_line_idx, year_token}]
      - meta: {W, H, text_backend, errors}
    All bboxes are pixel [x, y, w, h].
    """
    img = cv2.imread(image_path)
    if img is None:
        return {
            "faces": [],
            "text_lines": [],
            "year_slices": [],
            "meta": {
                "W": 0,
                "H": 0,
                "errors": ["load_failed"]
            }
        }
    return propose_from_array(img)


if __name__ == "__main__":
    import sys, json
    if len(sys.argv) < 2:
        print("usage: m1_proposer.py <image_path>")
        sys.exit(1)
    out = propose(sys.argv[1])
    print(json.dumps(out, indent=2)[:4000])
