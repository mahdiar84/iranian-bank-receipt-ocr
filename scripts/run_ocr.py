import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.pipeline import OCRPipeline
from app.utils.io import save_json
from app.config import JSON_DIR


def main():
    parser = argparse.ArgumentParser(description="Run OCR pipeline on a single receipt image.")
    parser.add_argument("--image", required=True, help="Path to input image")
    parser.add_argument("--output", required=False, help="Path to output JSON file")
    args = parser.parse_args()

    image_path = Path(args.image)
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    pipeline = OCRPipeline()
    result = pipeline.process_receipt(str(image_path))

    if args.output:
        output_path = Path(args.output)
    else:
        JSON_DIR.mkdir(parents=True, exist_ok=True)
        output_path = JSON_DIR / f"{image_path.stem}.json"

    save_json(result, output_path)
    print(f"[OK] OCR result saved to: {output_path}")


if __name__ == "__main__":
    main()
