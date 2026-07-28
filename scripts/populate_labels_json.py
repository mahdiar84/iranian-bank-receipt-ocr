"""
Your dataset already has one JSON file per image (currently empty) -
this script fills those JSON files with the model's current prediction,
in an editable ground_truth block, instead of creating separate CSVs.

Matching rule: for `receipt_001.jpg`, it looks for `receipt_001.json`
first, then `receipt_001.jpg.json` (covers both common conventions).
If neither exists, it creates `receipt_001.json` next to the image.

Safe to re-run: a JSON file is only overwritten if its "status" is
still "needs_labeling" (or the file is empty/missing). Once you (or a
reviewer) set "status": "labeled", re-running this script leaves that
file untouched - so you can run it incrementally as new images land in
a folder without clobbering finished work.

Usage:
    python scripts/populate_labels_json.py --input-dir data/clean_dataset/train
    python scripts/populate_labels_json.py --input-dir data/clean_dataset/val
    python scripts/populate_labels_json.py --input-dir data/clean_dataset/test

Then open each split folder and edit the "ground_truth" block in every
JSON where the prediction is wrong. When a file is correct/corrected,
set "status" to "labeled" (a text editor find-and-replace across the
folder works, or do it from the Streamlit review UI - see review_ui/app.py).
"""

import argparse
import json
import sys
from pathlib import Path

from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.pipeline import OCRPipeline

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
LOW_CONFIDENCE_THRESHOLD = 0.70

FIELD_NAMES = ["bank_name", "amount", "currency", "date", "tracking_number"]


def collect_images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS)


def find_label_json(image_path: Path) -> Path:
    """Match convention A: receipt_001.json, or convention B: receipt_001.jpg.json."""
    candidate_a = image_path.with_suffix(".json")
    if candidate_a.exists():
        return candidate_a
    candidate_b = image_path.parent / f"{image_path.name}.json"
    if candidate_b.exists():
        return candidate_b
    return candidate_a  # doesn't exist yet -> create using convention A


def is_untouched(label_path: Path) -> bool:
    """True for missing, legacy-placeholder, or still-unlabeled records."""
    if not label_path.exists():
        return True
    raw = label_path.read_text(encoding="utf-8").strip()
    if not raw:
        return True
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return True
    if data.get("status") == "needs_labeling":
        return True
    if data.get("status") in {"labeled", "verified"}:
        return False
    legacy_fields = data.get("extracted_fields")
    return (
        isinstance(legacy_fields, dict)
        and all(value is None for value in legacy_fields.values())
        and data.get("raw_text") is None
    )


def build_label_record(image_path: Path, result: dict) -> dict:
    fields = result["fields"]
    return {
        "image": image_path.name,
        "status": "needs_labeling",  # human sets this to "labeled" once corrected/verified
        "ocr_prediction": {
            "model_version": result["model_version"],
            "average_confidence": result["average_confidence"],
            "normalized_text": result["normalized_text"],
            "template_match": result.get("template_match", {}),
            "fields": {name: fields[name]["value"] for name in FIELD_NAMES},
        },
        # Edit this block. Starts as a copy of the prediction so you only
        # have to fix what's wrong, not retype everything.
        "ground_truth": {
            "text": result["normalized_text"],
            "bank_name": fields["bank_name"]["value"],
            "amount": fields["amount"]["value"],
            "currency": fields["currency"]["value"],
            "date": fields["date"]["value"],
            "tracking_number": fields["tracking_number"]["value"],
        },
        "needs_review": result["average_confidence"] < LOW_CONFIDENCE_THRESHOLD,
    }


def main():
    parser = argparse.ArgumentParser(description="Populate empty per-image label JSONs with OCR predictions.")
    parser.add_argument("--input-dir", required=True, help="Split folder, e.g. data/clean_dataset/train")
    parser.add_argument("--force", action="store_true",
                         help="Overwrite even files already marked 'labeled' (use with care)")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    images = collect_images(input_dir)
    if not images:
        raise ValueError(f"No images found under {input_dir}")

    pipeline = OCRPipeline()
    written, skipped, failed = 0, 0, 0

    for image_path in tqdm(images, desc=f"Labeling {input_dir.name}"):
        label_path = find_label_json(image_path)

        if not args.force and not is_untouched(label_path):
            skipped += 1
            continue

        try:
            result = pipeline.process_receipt(str(image_path))
            record = build_label_record(image_path, result)
            label_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
            written += 1
        except Exception as e:
            label_path.write_text(
                json.dumps({"image": image_path.name, "status": "error", "error": str(e)},
                           ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            failed += 1

    print(f"\n[OK] {written} label files written, {skipped} already labeled (kept as-is), {failed} failed.")
    print(f"[NEXT] Edit the 'ground_truth' block in each JSON under {input_dir} where the prediction is "
          f"wrong, then set \"status\": \"labeled\". Files flagged \"needs_review\": true had low OCR "
          f"confidence - check those first.")


if __name__ == "__main__":
    main()
