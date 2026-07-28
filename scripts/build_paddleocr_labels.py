"""
Builds PaddleOCR *recognition* fine-tuning label files from full receipt
images.

Why line-level crops: PaddleOCR's recognition model is trained on single
text-line images paired with their transcription (format: `path<TAB>label`
per line, one file per line-crop) - NOT on full receipt images. This
script does the cropping for you using the existing detector, so you
only have to correct predicted text, not draw boxes.

Two-step workflow:

  STEP 1 - extract: run detection+recognition on full receipt images,
  crop every detected text line, save crops + a review CSV with the
  model's current prediction for each crop.

      python scripts/build_paddleocr_labels.py extract \
          --input-dir data/clean_dataset/train \
          --output-dir labels/train_lines

  -> open labels/train_lines/review.csv, fix the `corrected_text`
     column for any wrong lines (delete the row if a crop is garbage/
     not text), save.

  STEP 2 - finalize: turn the corrected CSV into the exact format
  PaddleOCR's training code expects (train_list.txt) plus a character
  dictionary covering every character in your corrected labels.

      python scripts/build_paddleocr_labels.py finalize \
          --review-csv labels/train_lines/review.csv \
          --output-list labels/train_lines/rec_train_list.txt \
          --dict-out labels/persian_dict.txt

  Run the same two steps against clean_dataset/val to get a val list.
  Merge the two dict.txt outputs (union of characters) before training -
  train and val must share one dictionary.
"""

import argparse
import csv
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.utils.text_normalizer import canonicalize_text

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def collect_images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS)


def crop_box(image, box: list[list[int]]):
    """Axis-aligned crop from a (possibly rotated) quadrilateral box.
    Good enough for mostly-horizontal receipt text; if your receipts have
    heavily rotated lines, switch this to a perspective warp instead."""
    xs = [pt[0] for pt in box]
    ys = [pt[1] for pt in box]
    x1, x2 = max(min(xs), 0), max(xs)
    y1, y2 = max(min(ys), 0), max(ys)
    if x2 <= x1 or y2 <= y1:
        return None
    return image[y1:y2, x1:x2]


def cmd_extract(args):
    from app.ocr.paddle_ocr_engine import PaddleOCREngine
    from app.preprocessing.image_preprocessor import ImagePreprocessor

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    crops_dir = output_dir / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)

    images = collect_images(input_dir)
    if not images:
        raise ValueError(f"No images found under {input_dir}")

    preprocessor = ImagePreprocessor()
    ocr_engine = PaddleOCREngine()

    review_path = output_dir / "review.csv"
    fieldnames = [
        "crop_path",
        "predicted_text",
        "corrected_text",
        "confidence",
        "source_image",
    ]
    completed_sources = set()
    rows_written = 0
    if review_path.exists():
        with open(review_path, "r", encoding="utf-8-sig") as existing:
            for row in csv.DictReader(existing):
                completed_sources.add(row.get("source_image", ""))
                rows_written += 1

    file_exists = review_path.exists() and review_path.stat().st_size > 0
    with open(review_path, "a", newline="", encoding="utf-8-sig") as review_file:
        writer = csv.DictWriter(review_file, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()

        for image_index, image_path in enumerate(images, start=1):
            if str(image_path) in completed_sources:
                continue

            tmp_processed = crops_dir / f"__tmp_{image_path.stem}.jpg"
            preprocessor.preprocess(str(image_path), str(tmp_processed))
            try:
                ocr_data = ocr_engine.run(str(tmp_processed))
                image = cv2.imread(str(tmp_processed))
            finally:
                tmp_processed.unlink(missing_ok=True)

            image_rows = []
            for line_index, line in enumerate(ocr_data["lines"]):
                crop = crop_box(image, line["box"])
                if crop is None or crop.size == 0:
                    continue
                crop_name = f"{image_path.stem}_{line_index:03d}.jpg"
                crop_path = crops_dir / crop_name
                cv2.imwrite(str(crop_path), crop)
                image_rows.append(
                    {
                        "crop_path": str(crop_path.relative_to(output_dir)),
                        "predicted_text": line["text"],
                        "corrected_text": line["text"],
                        "confidence": round(line["confidence"], 4),
                        "source_image": str(image_path),
                    }
                )

            writer.writerows(image_rows)
            review_file.flush()
            rows_written += len(image_rows)
            print(
                f"[PROGRESS] {image_index}/{len(images)} images, "
                f"{rows_written} total crops",
                flush=True,
            )

    print(f"[OK] Cropped {rows_written} text lines from {len(images)} images.")
    print(f"[OK] Review CSV: {review_path}")
    print("[NEXT] Correct 'corrected_text' for wrong crops (delete rows for garbage crops), "
          "then run the 'finalize' command.")


def cmd_finalize(args):
    review_csv = Path(args.review_csv)
    output_list = Path(args.output_list)
    dict_out = Path(args.dict_out)
    output_list.parent.mkdir(parents=True, exist_ok=True)

    charset: set[str] = set()
    lines_written = 0

    with open(review_csv, "r", encoding="utf-8-sig") as f, \
         open(output_list, "w", encoding="utf-8") as out:
        reader = csv.DictReader(f)
        for row in reader:
            text = (row.get("corrected_text") or "").strip()
            crop_path = (row.get("crop_path") or "").strip()
            confidence = float(row.get("confidence") or 0.0)
            if confidence < args.min_confidence:
                continue
            if args.canonicalize:
                text = canonicalize_text(text)
            if args.max_length and len(text) > args.max_length:
                continue
            if not text or not crop_path:
                continue  # skip deleted/garbage rows
            out.write(f"{crop_path}\t{text}\n")
            charset.update(text)
            lines_written += 1

    # PaddleOCR dict format: one character per line, no header.
    # If dict_out already exists, merge (so train + val share one dict).
    existing_chars: set[str] = set()
    if dict_out.exists():
        with open(dict_out, "r", encoding="utf-8") as f:
            existing_chars = {line.rstrip("\n") for line in f if line.rstrip("\n")}

    merged = sorted(existing_chars | charset)
    dict_out.parent.mkdir(parents=True, exist_ok=True)
    with open(dict_out, "w", encoding="utf-8") as f:
        for ch in merged:
            f.write(ch + "\n")

    print(f"[OK] Wrote {lines_written} label lines to {output_list}")
    print(f"[OK] Character dictionary ({len(merged)} chars) at {dict_out}")
    print("[NOTE] If you run finalize again for train AND val, point --dict-out at the SAME file "
          "both times so the dictionary covers both splits.")


def main():
    parser = argparse.ArgumentParser(description="Build PaddleOCR recognition labels from receipt images.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_extract = sub.add_parser("extract", help="Crop text lines + write a review CSV")
    p_extract.add_argument("--input-dir", required=True)
    p_extract.add_argument("--output-dir", required=True)
    p_extract.set_defaults(func=cmd_extract)

    p_finalize = sub.add_parser("finalize", help="Turn a corrected review CSV into PaddleOCR label files")
    p_finalize.add_argument("--review-csv", required=True)
    p_finalize.add_argument("--output-list", required=True)
    p_finalize.add_argument("--dict-out", required=True)
    p_finalize.add_argument(
        "--min-confidence",
        type=float,
        default=0.0,
        help="Skip pseudo-labeled crops below this OCR confidence.",
    )
    p_finalize.add_argument(
        "--canonicalize",
        action="store_true",
        help="Normalize Persian characters and digits before writing labels.",
    )
    p_finalize.add_argument(
        "--max-length",
        type=int,
        default=0,
        help="Skip labels longer than this value; 0 disables the limit.",
    )
    p_finalize.set_defaults(func=cmd_finalize)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
