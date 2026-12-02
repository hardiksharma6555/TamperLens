# TamperLens

Code for **TamperLens: Tool-Augmented Vision-Language Agents for Document
Forgery Detection and Localization** (BMVC 2026).
Paper: <https://www.bmva-archive.org.uk/bmvc/2026/assets/papers/00828.pdf>

TamperLens detects and localises tampering in identity documents and
scene-text images. A lightweight region proposer finds candidate areas
(text lines, faces, date/year slices); per-region forensic evidence (ELA, SRM,
noise, contrast, frequency, colour) is computed for each area and assembled
into an evidence pack. A fine-tuned Qwen3-VL-8B backbone reads the image and
the evidence pack, reasons through a six-step forensic chain of thought, may
call forensic tools (three of them introduced in the paper: Cross-Field
Checksum Inference, Guilloché-Flow Consistency and Template Coherence), and
outputs a verdict with grounding boxes. The pipeline can also run without the
VLM, in a deterministic mode where the tools alone produce the verdict and
boxes. The deterministic mode is a diagnostic, tools-only baseline; it is not
the model evaluated in the paper.

**Trained weights are not included in this repository.**

## Repository layout

```
train_headline.sh              headline model: full fine-tune launcher (qwen-vl-finetune + DeepSpeed)
eval_joint_cot.py              headline model: OSTF + FantasyID evaluation
extract_ocr_cache.py           training data: FantasyID OCR cache
generate_ostf_evidence.py      training data: per-region evidence, OSTF
generate_fantasyid_evidence.py training data: per-region evidence, FantasyID
generate_*_cot_templates.py    training data: chain-of-thought targets
generate_*_cot_jsonl.py        training data: SFT JSONL files (data/sft/)
qwen-vl-finetune/              dataset registration for the training framework (see its README)

bmvc_v4/tamperlens/            TamperLens pipeline
  run_tamperlens.py            driver (deterministic or VLM mode) -> unified prediction JSONL
  run_tamperlens.sh            VLM mode + evaluation launcher
  pipeline.py                  region proposal, evidence pack, deterministic tools, box fusion
  region_features.py           per-region forensic features from image pixels
  system_prompt.py             six-step chain-of-thought system prompt
  lineselect.py                per-line candidate selection (prompt, parser, SFT target)
  build_lineselect_sft.py      SFT data for per-line selection
  fid_fieldtarget_localize.py  field-type prior baseline for FantasyID
bmvc_v4/tools/                 forensic tools (OCR, faces, ArcFace identity, guilloché flow,
                               template coherence, document checksums, DINOv3 / CLIP / GroundingDINO
                               tools, suspicion RPN) and their smoke tests
bmvc_v4/tool_agent/            tool registry (JSON schemas + dispatch), agent-trace synthesis,
                               tool-agent LoRA SFT (train_a5_sft.py, run_a5_sft.sh)
bmvc_v4/adapters/              FantasyID LoRA adapter trainer (FSDP)
bmvc_v4/fair_bench/            canonical splits and the unified evaluation (eval_unified.py)
FantasyID/localization/        image-only region proposer (m1_proposer.py)
ForensicCoT_v2/rewards/        output parser and box / mask rewards
```

## Installation

Python 3.10 or newer.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt        # everything (GPU inference, training, optional tools)
# or, for the deterministic CPU pipeline only:
pip install -r requirements-cpu.txt
```

The backbone defaults to the Hugging Face model `Qwen/Qwen3-VL-8B-Instruct`
(downloaded on first use). Set `TAMPERLENS_BACKBONE` or pass `--backbone` to use
a local copy. Optional tool back-ends (EasyOCR, MediaPipe, InsightFace, timm,
GroundingDINO / CLIP / DINOv3 weights) are loaded lazily; when one is missing
the tool reports an error or the proposer falls back to OpenCV (Haar faces,
morphological text-line detection). EasyOCR downloads its detector and
recogniser weights on first use.

Run all commands from the repository root.

## Data layout

Datasets are not distributed with this code. Obtain OSTF and FantasyID from
their authors and place them as follows (or set `TAMPERLENS_DATA` to another
root):

```
data/
  OSTF/
    pks/<method>_{train,test}.pk    # anytext, derend, diffste, mostel, srnet, stefann, textdiff, textocr, udifftext
    <images referenced by the .pk keys>
  FantasyID/
    train.csv, test.csv             # columns: path,is_attack,attack_type
    train/..., test/...             # images, each with a per-image .json region annotation
  splits/                           # written by bmvc_v4/fair_bench/build_canonical_split.py
  sft/                              # written by generate_*_cot_jsonl.py
outputs/                            # predictions, metrics, checkpoints (created by the scripts)
artifacts/                          # fitted tool artifacts (template prior, suspicion RPN, ...)
```

## (A) Headline model: training and evaluation

Full fine-tune of Qwen3-VL-8B-Instruct (vision tower frozen, projector and LLM
tuned) on joint OSTF + FantasyID chain-of-thought data with the per-region
evidence block in the prompt.

1. Build the training data (CPU):

   ```bash
   python extract_ocr_cache.py --fantasyid-root data/FantasyID --split train
   python generate_ostf_evidence.py --ostf-dir data/OSTF --split train
   python generate_fantasyid_evidence.py --fantasyid-dir data/FantasyID --splits train
   python generate_ostf_cot_templates.py
   python generate_fantasyid_cot_templates.py
   python generate_ostf_cot_jsonl.py
   python generate_fantasyid_cot_jsonl.py
   ```

   The evidence scripts take `--region-source annotation` (default: regions
   are the annotated text boxes) or `--region-source detected` (regions come
   from the text-line proposer in `FantasyID/localization/m1_proposer.py`,
   which `eval_joint_cot.py` also uses; labels are assigned by overlap with
   the annotated tampered regions).

2. Install the `qwen-vl-finetune` framework and register the datasets, as
   described in [qwen-vl-finetune/README.md](qwen-vl-finetune/README.md).

3. Train (8 GPUs by default; edit the variables at the top of the script or
   override them from the environment):

   ```bash
   GPUS=0,1,2,3,4,5,6,7 OUTPUT_DIR="$PWD/outputs/headline_qwen3vl" bash train_headline.sh
   ```

4. Evaluate (image-level detection metrics). `eval_joint_cot.py` builds the evidence block (text-line
   proposer + per-region ELA/SRM) and the FantasyID OCR text from each test
   image; install EasyOCR for the OCR text.

   ```bash
   export TAMPERLENS_CHECKPOINT="$PWD/outputs/headline_qwen3vl"
   python eval_joint_cot.py --ostf-only --out-dir outputs/eval_ostf
   python eval_joint_cot.py --fid-only  --out-dir outputs/eval_fid
   ```

   Metrics are written to `<out-dir>/joint_cot_metrics.json` and per-image
   predictions to `<out-dir>/joint_cot_predictions.jsonl`.

## (B) Tool-augmented TamperLens pipeline

1. Build the canonical splits (one JSON line per image with normalised
   ground-truth boxes):

   ```bash
   python bmvc_v4/fair_bench/build_canonical_split.py      # -> data/splits/canonical_{train,val,test}.jsonl
   ```

2. Optional: fit the Template Coherence prior on the annotated field regions
   of the training split (without
   it the deterministic mode skips that tool and says so in each record):

   ```bash
   python -m bmvc_v4.tools.template_coherence \
       --train data/splits/canonical_train.jsonl --out artifacts/template_coherence_prior.json
   ```

3. Deterministic mode (CPU, no VLM): the proposer, the evidence pack and the
   Guilloché-Flow / Cross-Field Checksum / Template Coherence tools. The
   checksum tool runs when OCR (EasyOCR) reads a complete machine-readable
   zone; skipped tools are listed in each record's `tools_skipped`.

   ```bash
   python -m bmvc_v4.tamperlens.run_tamperlens \
       --manifest data/splits/canonical_test.jsonl --domain fid \
       --mode deterministic --out outputs/preds_tamperlens_det.jsonl
   ```

4. VLM mode (GPU): Qwen3-VL-8B with a trained LoRA adapter runs the multi-turn
   tool loop; `--fuse-tools` adds the deterministic tool boxes to the grounding
   output.

   ```bash
   python -m bmvc_v4.tamperlens.run_tamperlens \
       --manifest data/splits/canonical_test.jsonl --mode vlm --fuse-tools \
       --adapter /path/to/lora_adapter --out outputs/preds_tamperlens_vlm.jsonl
   # or: TAMPERLENS_ADAPTER=/path/to/lora_adapter bash bmvc_v4/tamperlens/run_tamperlens.sh
   ```

5. Evaluate any prediction file (detection F1, region-level F1/mIoU,
   pixel-level F1/AUC, per dataset and per manipulation method):

   ```bash
   python bmvc_v4/fair_bench/eval_unified.py \
       --preds outputs/preds_tamperlens_det.jsonl \
       --gt data/splits/canonical_test.jsonl \
       --method_name tamperlens_det --out outputs/metrics_tamperlens_det.json
   ```

Each prediction record has `image_id`, `label`, `score`, `boxes` (normalised
xyxy), `box_scores`, `mask`, plus `status`, `n_regions`, `tools_run`,
`tools_skipped` and `tool_errors`, so images that failed can be separated from real "pristine"
predictions.

Environment variables: `TAMPERLENS_BACKBONE` (backbone id or path),
`TAMPERLENS_ADAPTER` (LoRA adapter for VLM mode), `TAMPERLENS_CHECKPOINT`
(headline checkpoint for `eval_joint_cot.py`), `TAMPERLENS_DATA` (data root),
`TAMPERLENS_TEMPLATE_PRIOR` (template prior JSON), `TAMPERLENS_OCR`
(`auto`/`easyocr`/`cv`) and `TAMPERLENS_FACE` (`auto`/`mediapipe`/`haar`) to
force proposer back-ends.

## Optional: adapter and tool training

- Tool-agent LoRA (multi-turn tool-call traces):
  `python -m bmvc_v4.tool_agent.synthesize_traces_v2` then
  `V2_ADAPTER=/path/to/stage1_lora bash bmvc_v4/tool_agent/run_a5_sft.sh`.
- FantasyID LoRA adapter (FSDP):
  `V2_ADAPTER=/path/to/stage1_lora DATA=/path/to/fid_sft.jsonl bash bmvc_v4/adapters/run_fid_adapter_fsdp.sh`.
- Per-line selection SFT data: `python -m bmvc_v4.tamperlens.build_lineselect_sft --help`.
- Suspicion RPN tool: `python -m bmvc_v4.tools.build_suspicion_dataset`
  (needs the evidence caches from step A1), then
  `python -m bmvc_v4.tools.train_suspicion_rpn` (writes `artifacts/suspicion_rpn.pt`).

The stage-1 LoRA trainer that produces the adapter used by these scripts and
by VLM mode is not included in this repository.

## License

Apache License 2.0, see [LICENSE](LICENSE).

## Citation

```bibtex
@inproceedings{sharma2026tamperlens,
  title     = {TamperLens: Tool-Augmented Vision-Language Agents for Document Forgery Detection and Localization},
  author    = {Sharma, Hardik and Negi, Aashish and Chaudhary, Sachin and Hambarde, Praful and Shukla, Amit},
  booktitle = {British Machine Vision Conference (BMVC)},
  year      = {2026},
  url       = {https://www.bmva-archive.org.uk/bmvc/2026/assets/papers/00828.pdf}
}
```
