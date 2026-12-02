"""Dataset entries for the headline model, in the format of the
qwen-vl-finetune dataset registry (qwenvl/data/__init__.py).

The JSONL files are written by generate_ostf_cot_jsonl.py and
generate_fantasyid_cot_jsonl.py (default location: data/sft/). Image paths
inside them are absolute, so data_path is empty.

Register them under the names "ostf_cot" and "fantasyid_cot" in the
framework's dataset registry (qwenvl/data/__init__.py); see README.md in
this directory. train_headline.sh puts QWENVL_DIR on PYTHONPATH.
"""
import os
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
_SFT_DIR = Path(
    os.environ.get("TAMPERLENS_SFT_DIR",
                   _REPO / os.environ.get("TAMPERLENS_DATA", "data") / "sft"))

OSTF_COT = {
    "annotation_path": str(_SFT_DIR / "ostf-train-cot.jsonl"),
    "data_path": "",
}

FANTASYID_COT = {
    "annotation_path": str(_SFT_DIR / "fantasyid-train-cot.jsonl"),
    "data_path": "",
}
