import argparse
import sys
import time
from pathlib import Path
from statistics import mean

from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.pipeline import OCRPipeline
from app.utils.io import save_json


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def collect_images(folder: Path) -> list[Path]:
    return [p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS]


def main():
    parser = argparse.ArgumentParser(description="Benchmark OCR pipeline on a folder of images.")
    parser.add_argument("--input-dir", required=True, help="Folder containing receipt images")
    parser.add_argument("--report", required=False, default="outputs/benchmark_report.json")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    images = collect_images(input_dir)
    if not images:
        raise ValueError("No images found in input directory.")

    pipeline = OCRPipeline()
    times = []
    reports = []

    for image_path in tqdm(images, desc="Benchmarking"):
        start = time.perf_counter()
        try:
            result = pipeline.process_receipt(str(image_path))
            elapsed = time.perf_counter() - start
            times.append(elapsed)

            reports.append({
                "image": str(image_path),
                "success": True,
                "elapsed_seconds": round(elapsed, 4),
                "average_confidence": result["average_confidence"],
                "fields": result["fields"],
            })
        except Exception as e:
            elapsed = time.perf_counter() - start
            reports.append({
                "image": str(image_path),
                "success": False,
                "elapsed_seconds": round(elapsed, 4),
                "error": str(e),
            })

    summary = {
        "total_images": len(images),
        "successful_images": sum(1 for r in reports if r["success"]),
        "failed_images": sum(1 for r in reports if not r["success"]),
        "average_time_seconds": round(mean(times), 4) if times else None,
        "details": reports,
    }

    save_json(summary, args.report)
    print(f"[OK] Benchmark report saved to: {args.report}")


if __name__ == "__main__":
    main()
