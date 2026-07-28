import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent

OCR_LANG = os.getenv("OCR_LANG", "fa")
OCR_USE_GPU = os.getenv("OCR_USE_GPU", "false").lower() == "true"
OCR_DET_MODEL_NAME = os.getenv("OCR_DET_MODEL_NAME", "PP-OCRv5_server_det")
OCR_REC_MODEL_NAME = os.getenv("OCR_REC_MODEL_NAME", "arabic_PP-OCRv5_mobile_rec")
OCR_DET_MODEL_DIR = os.getenv("OCR_DET_MODEL_DIR") or None
OCR_REC_MODEL_DIR = os.getenv("OCR_REC_MODEL_DIR") or None
OCR_MIN_LINE_CONFIDENCE = float(os.getenv("OCR_MIN_LINE_CONFIDENCE", "0.25"))
OCR_DET_LIMIT_SIDE_LEN = int(os.getenv("OCR_DET_LIMIT_SIDE_LEN", "1800"))
OCR_REC_BATCH_SIZE = int(os.getenv("OCR_REC_BATCH_SIZE", "8"))
OCR_MAX_IMAGE_BYTES = int(os.getenv("OCR_MAX_IMAGE_BYTES", str(12 * 1024 * 1024)))
OCR_MAX_IMAGE_PIXELS = int(os.getenv("OCR_MAX_IMAGE_PIXELS", "24000000"))
OCR_SAVE_PROCESSED = os.getenv("OCR_SAVE_PROCESSED", "false").lower() == "true"
OCR_REVIEW_THRESHOLD = float(os.getenv("OCR_REVIEW_THRESHOLD", "0.72"))
OCR_PREPROCESS_MODE = os.getenv("OCR_PREPROCESS_MODE", "minimal").strip().lower()
OCR_PREPROCESS_MAX_SIDE = int(os.getenv("OCR_PREPROCESS_MAX_SIDE", "1800"))


def _path_from_env(name: str, default: str) -> Path:
    value = Path(os.getenv(name, default))
    return value if value.is_absolute() else BASE_DIR / value


OUTPUT_DIR = _path_from_env("OUTPUT_DIR", "outputs")
PROCESSED_DIR = _path_from_env("PROCESSED_DIR", "outputs/processed")
JSON_DIR = _path_from_env("JSON_DIR", "outputs/json")
