# qwen-vl-finetune (training framework)

The headline model is trained with the `qwen-vl-finetune` framework from the
official Qwen vision-language repositories (check its license). Its `qwenvl/`
package (`qwenvl/train/train_qwen.py`, `qwenvl/data/data_qwen.py`,
`qwenvl/data/__init__.py`, ...) and `scripts/zero3.json` are **not included
in this repository**. Use a version that supports Qwen3-VL.

Setup:

1. Copy (or symlink) the framework's `qwenvl/` directory and
   `scripts/zero3.json` into this directory, or point `QWENVL_DIR` at your own
   checkout of `qwen-vl-finetune`:

   ```
   qwen-vl-finetune/
     qwenvl/            <- from the framework
     scripts/zero3.json <- from the framework
     tamperlens_datasets.py
   ```

2. Copy `tamperlens_datasets.py` next to `qwenvl/` (if you use your own
   checkout) and register the two datasets under the names `ostf_cot` and
   `fantasyid_cot` in the framework's dataset registry
   (`qwenvl/data/__init__.py`). Check the registry's variable name in your
   version of the framework; for a registry dict named `data_dict`:

   ```python
   from tamperlens_datasets import OSTF_COT, FANTASYID_COT
   data_dict["ostf_cot"] = OSTF_COT
   data_dict["fantasyid_cot"] = FANTASYID_COT
   ```

   `train_headline.sh` puts `QWENVL_DIR` on `PYTHONPATH`, so the import
   resolves when `tamperlens_datasets.py` sits in `QWENVL_DIR`.

   The entries point to `data/sft/ostf-train-cot.jsonl` and
   `data/sft/fantasyid-train-cot.jsonl` (override the directory with
   `TAMPERLENS_SFT_DIR`).

3. Launch training from the repository root with `bash train_headline.sh`.
