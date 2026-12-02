"""Parse v2-schema model output into structured fields.

Expected schema:
  <think>...</think>
  <answer>
  manipulated|authentic
  <regions>
  <|object_ref_start|>label<|object_ref_end|><|box_start|>(x0,y0),(x1,y1)<|box_end|>
  ...
  </regions>
  </answer>

Coords are integers in [0,1000].
"""
import re

_BOX_RE = re.compile(
    r"<\|box_start\|>\s*\((\d+)\s*,\s*(\d+)\)\s*,\s*\((\d+)\s*,\s*(\d+)\)\s*<\|box_end\|>"
)
_LABEL_RE = re.compile(r"<answer>\s*(manipulated|authentic)\b", re.IGNORECASE)
_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
_REGIONS_RE = re.compile(r"<regions>(.*?)</regions>",
                         re.DOTALL | re.IGNORECASE)
_REGION_CITE_RE = re.compile(r"\bR(\d+)\b")


def parse_response(text: str):
    """Return dict with keys: label, boxes, think, has_think, has_answer, has_regions,
    is_format_valid, cited_region_ids.

    label is in {'manipulated', 'authentic', 'unknown'}.
    boxes is a list of [x0,y0,x1,y1] integers in [0,1000].
    cited_region_ids is a list of strings like 'R3'.
    """
    out = {
        "label": "unknown",
        "boxes": [],
        "think": "",
        "has_think": False,
        "has_answer": False,
        "has_regions": False,
        "is_format_valid": False,
        "cited_region_ids": [],
    }

    m = _THINK_RE.search(text)
    if m:
        out["has_think"] = True
        out["think"] = m.group(1).strip()
        out["cited_region_ids"] = [
            "R" + n for n in _REGION_CITE_RE.findall(out["think"])
        ]

    out["has_answer"] = "<answer>" in text and "</answer>" in text

    rm = _REGIONS_RE.search(text)
    if rm:
        out["has_regions"] = True
        for x0, y0, x1, y1 in _BOX_RE.findall(rm.group(1)):
            x0, y0, x1, y1 = int(x0), int(y0), int(x1), int(y1)
            if 0 <= x0 <= 1000 and 0 <= y0 <= 1000 and 0 <= x1 <= 1000 and 0 <= y1 <= 1000:
                if x1 > x0 and y1 > y0:
                    out["boxes"].append([x0, y0, x1, y1])

    lm = _LABEL_RE.search(text)
    if lm:
        out["label"] = lm.group(1).lower()

    out["is_format_valid"] = (out["has_think"] and out["has_answer"]
                              and out["has_regions"]
                              and out["label"] in ("manipulated", "authentic"))
    return out


if __name__ == "__main__":
    sample = (
        "<think>\nStep 1 - Consistency: R3, R4 are outliers.\n"
        "Step 2 - Artifacts: SRM elevated.\nStep 3 - Visual: font drift.\n</think>\n"
        "<answer>\nmanipulated\n<regions>\n"
        "<|object_ref_start|>tampered_text<|object_ref_end|>"
        "<|box_start|>(266,685),(736,829)<|box_end|>\n"
        "<|object_ref_start|>tampered_text<|object_ref_end|>"
        "<|box_start|>(358,167),(672,304)<|box_end|>\n"
        "</regions>\n</answer>")
    import json
    print(json.dumps(parse_response(sample), indent=2))
