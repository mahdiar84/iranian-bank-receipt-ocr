# Iranian Bank Receipt OCR

Production-shaped MVP for local Persian receipt OCR, structured field
extraction, confidence-based human review, dataset labeling, evaluation,
fine-tuning, and duplicate detection.

## MVP status

The repository now contains:

- `POST /v1/receipts/ocr`: multipart image upload and structured OCR response.
- `GET /health` and `GET /ready`: process and model readiness probes.
- Local PaddleOCR inference with optional fine-tuned model paths.
- Bounded upload/pixel validation and unique temporary files.
- Serialized access to the inference engine for safe single-process serving.
- Receipt quality scoring and explicit `needs_review` reasons.
- Rule-based Persian bank, amount, date, currency, and tracking extraction.
- Streamlit human-review and per-image JSON labeling workflow.
- CER/WER and field-level evaluation scripts.
- Recognition fine-tuning data/config generation.
- Docker and Compose packaging for a CPU MVP deployment.
- Unit tests for normalization, extraction, and quality scoring.

## Quick start

Use Python 3.10 for the pinned Paddle stack:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
pytest -q
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

The first model initialization may download PaddleOCR weights. For an
offline/commercial deployment, download and version the models ahead of
time and set `OCR_DET_MODEL_DIR`, `OCR_REC_MODEL_DIR`,
`OCR_CLS_MODEL_DIR`, and `OCR_REC_CHAR_DICT_PATH` in `.env`.

Test the API:

```bash
curl -X POST http://localhost:8000/v1/receipts/ocr \
  -F "file=@data/clean_dataset/test/receipt_1025.jpg"
```

Or build the CPU container:

```bash
cp .env.example .env
docker compose up --build
```

Keep one Uvicorn worker per model instance. Scale with multiple containers
after measuring RAM and latency; each worker loads a separate OCR model.

The default `PP-OCRv5_server_det` profile prioritizes accuracy. On the
audited 4-core/3.8 GB WSL machine it uses roughly 2.4 GB RAM and takes
about 32 seconds per warm receipt. For lower-cost operation, set
`OCR_DET_MODEL_NAME=PP-OCRv5_mobile_det`; it uses roughly 1 GB RAM and
takes about 6-7 seconds, but may truncate difficult amount lines.

## MVP acceptance gates

Do not claim commercial accuracy until all of these are measured on a
human-labeled, leakage-free test set:

1. Dataset split verification completes with no cross-split duplicates.
2. Every test image has human-verified full text and target fields.
3. Field accuracy is reported separately for bank, amount, date, and
   tracking number; missing labels are not counted as correct.
4. The chosen operating threshold reports auto-accepted accuracy and
   human-review rate together.
5. P50/P95 latency, failure rate, and peak memory are measured on the
   actual deployment hardware.
6. Fine-tuned checkpoints are promoted only when they beat the previous
   model on the untouched test split.

## Current audit findings

The July 23, 2026 repository audit found:

- 836 train, 113 validation, and 115 test images.
- All 1,064 JSON files are legacy empty placeholders, not ground truth.
- 17 exact duplicate groups cross split boundaries.

Do not train or quote accuracy from the current split. First move every
copy of the same receipt into one split only, then label the untouched test
set. Re-run this hard gate until it exits successfully:

```bash
python3.10 scripts/audit_dataset.py \
  --dataset-dir data/clean_dataset \
  --report outputs/dataset_audit.json \
  --fail-on-not-ready
```

## Implementation order

1. Run the dataset audit and resolve every cross-split duplicate.
2. Populate and human-correct labels, starting with the test split.
3. Collect test labels and measure the current baseline.
4. Review the worst field failures and correct the extraction rules.
5. Build and correct line crops for train/validation.
6. Fine-tune recognition, export the model, and configure its paths.
7. Re-run evaluation and choose a review threshold using business risk.
8. Load-test the API on target hardware.
9. Deploy the container behind TLS with authentication and encrypted
   receipt storage.
10. Feed reviewer corrections back into versioned training datasets.

## Components

| Area | File(s) | What it does |
|---|---|---|
| API | `app/api/main.py` | Upload validation, health/readiness probes, and structured OCR endpoint |
| Runtime | `Dockerfile`, `docker-compose.yml` | Reproducible CPU MVP service |
| OCR/ML | `app/classification/template_classifier.py` | Identifies the bank from OCR text (position-weighted keyword matching), now wired into `pipeline.py` |
| OCR/ML | `scripts/prepare_labels.py` | CSV-based label bootstrap (use `populate_labels_json.py` instead if you have per-image JSON files, as your dataset does) |
| OCR/ML | `scripts/populate_labels_json.py` | Fills your existing empty per-image JSON files with OCR predictions for in-place correction |
| OCR/ML | `scripts/collect_labels_from_json.py` | Gathers labeled JSON files into the CSV `evaluate_ocr.py` reads |
| OCR/ML | `scripts/build_paddleocr_labels.py` | Crops per-line text regions + builds PaddleOCR recognition training label files |
| OCR/ML | `scripts/finetune_recognition.py` | Generates the PaddleOCR fine-tuning YAML config + prints exact training commands |
| OCR/ML | `scripts/evaluate_ocr.py` | CER/WER + per-field accuracy against a labeled test set |
| OCR/ML | `app/model_registry.py` | JSON-backed model version/metrics history |
| Duplicate/QA | `app/duplicate/hashing.py` | SHA-256 (exact) + dHash (perceptual, near-duplicate) image hashing |
| Duplicate/QA | `app/duplicate/fuzzy_match.py` | rapidfuzz-based OCR text + field similarity |
| Duplicate/QA | `app/duplicate/scoring.py` | Weighted scoring rules -> `exact_duplicate` / `duplicate` / `needs_review` / `not_duplicate` |
| Duplicate/QA | `app/duplicate/duplicate_engine.py` | Ties hashing+scoring together with a local JSON ledger (swap for Postgres later) |
| Duplicate/QA | `scripts/split_dataset.py` | Splits a flat folder into train/val/test, and **verifies an existing split for train/test leakage** using the hashing module |
| Duplicate/QA | `review_ui/app.py` | Streamlit app: correct OCR fields, review ambiguous duplicate decisions, scan a folder for edge cases |

## Current dataset and model assumptions

1. **Your dataset**: `train`/`val`/`test` = 836 / 113 / 115 images
   (already a ~78/10/10 split), each image with an empty same-name JSON
   file. `populate_labels_json.py` fills those JSONs in place - no
   separate label files to keep in sync with the images.
2. **Fine-tuning target: recognition only**, using PaddleOCR's Arabic-script
   model (Persian shares that model group - there's no separate "Persian"
   PaddleOCR model). If detection is also missing lines on your receipts,
   say so and I'll add a detection fine-tuning config too.
3. The API is suitable for a single-node MVP. Duplicate and review state
   remain local JSON/CSV and must move to a transactional database before
   horizontal scaling or multi-user production use.
4. The Streamlit UI is an internal labeling/review tool, not the public
   customer-facing product.

## Setup

```bash
python3.10 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run order (copy-paste)

### 1. Sanity-check your existing split (do this first)
```bash
python scripts/split_dataset.py verify --dataset-dir data/clean_dataset
```
This flags any receipt that appears in more than one of train/val/test
(exact or near-duplicate) - fix that before you trust any accuracy numbers.

### 2. Run the current baseline on a few images
```bash
python scripts/run_ocr.py --image data/clean_dataset/test/some_receipt.jpg
python scripts/benchmark.py --input-dir data/clean_dataset/test --report outputs/benchmark_report.json
```

### 3. Bootstrap labels into your existing per-image JSON files
Your `train`/`val`/`test` folders each have an empty JSON per image
(e.g. `receipt_001.jpg` + `receipt_001.json`) - `populate_labels_json.py`
fills those with the model's current prediction in an editable
`ground_truth` block, so you correct in place instead of a separate file:
```bash
python scripts/populate_labels_json.py --input-dir data/clean_dataset/train
python scripts/populate_labels_json.py --input-dir data/clean_dataset/val
python scripts/populate_labels_json.py --input-dir data/clean_dataset/test
```
Open the JSON files (or use `streamlit run review_ui/app.py`, which
reads/writes this same format), fix the `ground_truth.text` and field
values wherever the prediction is wrong, and set `"status": "labeled"`.
Files with `"needs_review": true` had low OCR confidence - start there.
Re-running `populate_labels_json.py` is safe: it skips any file already
marked `"labeled"`.

Once a split has labeled files, collect them into the CSV
`evaluate_ocr.py` reads:
```bash
python scripts/collect_labels_from_json.py --input-dir data/clean_dataset/test --output labels/test_labels.csv
```
(You can run this partway through labeling - it only pulls in rows
already marked `"labeled"`/`"verified"`, so you can evaluate on a subset
while the rest is still being corrected. There's also
`scripts/prepare_labels.py`, a CSV-only version of the same bootstrap
step, in case you ever work with a dataset that doesn't have per-image
JSON files.)

### 4. Evaluate the baseline against your corrected test labels
```bash
python scripts/evaluate_ocr.py --labels labels/test_labels.csv --report outputs/eval_report.json --model-version-note "baseline"
```
This gives you a real CER/WER + field-accuracy number to beat.

### 5. Build recognition fine-tuning data (train + val)
```bash
python scripts/build_paddleocr_labels.py extract --input-dir data/clean_dataset/train --output-dir labels/train_lines
# correct labels/train_lines/review.csv, then:
python scripts/build_paddleocr_labels.py finalize --review-csv labels/train_lines/review.csv \
    --output-list labels/train_lines/rec_train_list.txt --dict-out labels/persian_dict.txt

python scripts/build_paddleocr_labels.py extract --input-dir data/clean_dataset/val --output-dir labels/val_lines
# correct labels/val_lines/review.csv, then:
python scripts/build_paddleocr_labels.py finalize --review-csv labels/val_lines/review.csv \
    --output-list labels/val_lines/rec_val_list.txt --dict-out labels/persian_dict.txt
```
Note both `finalize` calls point at the **same** `--dict-out` so train and
val share one character dictionary.

### 6. Generate the fine-tuning config + train (on a GPU machine)
```bash
python scripts/finetune_recognition.py \
    --train-list labels/train_lines/rec_train_list.txt \
    --val-list labels/val_lines/rec_val_list.txt \
    --dict-path labels/persian_dict.txt \
    --output-dir training/arabic_rec_finetune \
    --config-out training/persian_receipt_rec.yml
```
This prints the exact `git clone` / `wget` / `tools/train.py` commands.
Actual training needs the separate PaddleOCR training repo and a GPU -
it can't run inside this sandbox.

### 7. Re-evaluate with the fine-tuned model
Point `app/ocr/paddle_ocr_engine.py`'s `PaddleOCR(...)` constructor at your
exported model (`rec_model_dir=...`), then re-run step 4 with
`--model-version-note "finetune-v1"` and compare against the baseline
entry in `outputs/model_registry.json`.

### 8. Duplicate engine, standalone
```python
from app.pipeline import OCRPipeline
from app.duplicate.duplicate_engine import DuplicateEngine

pipeline = OCRPipeline()
engine = DuplicateEngine(ledger_path="outputs/duplicate_ledger.json")

result = pipeline.process_receipt("data/clean_dataset/test/receipt_1.jpg")
check = engine.check("data/clean_dataset/test/receipt_1.jpg", result, receipt_id="receipt_1")
print(check.decision)  # exact_duplicate | duplicate | needs_review | not_duplicate

if check.decision == "not_duplicate":
    engine.register("data/clean_dataset/test/receipt_1.jpg", result, receipt_id="receipt_1")
```

### 9. Review UI
```bash
streamlit run review_ui/app.py
```
Point the sidebar "Image folder" field at `data/clean_dataset/test` (or
any folder). Correct fields, confirm/reject duplicate matches, and use
the "Batch / edge cases" tab to scan a whole folder for low-confidence
or ambiguous items.

## Production evolution

- `OCRPipeline().process_receipt(path)` -> the API's `POST /receipts` handler calls this.
- `DuplicateEngine` -> swap `JsonLedger` for a Postgres-backed class with the
  same `all_records()` / `add_record()` interface; `scoring.py` doesn't change.
- `ModelRegistry` -> same pattern, swap the JSON file for a table.
- `review_ui/app.py`'s two integration points (`save_correction`,
  `confirm_duplicate_decision`) become API calls instead of local file writes.
