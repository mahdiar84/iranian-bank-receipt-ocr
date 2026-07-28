from pathlib import Path

import cv2
import numpy as np

from app.config import (
    OCR_MAX_IMAGE_BYTES,
    OCR_MAX_IMAGE_PIXELS,
    OCR_PREPROCESS_MAX_SIDE,
    OCR_PREPROCESS_MODE,
)


class ImagePreprocessor:
    VERSION = "opencv-receipt-v2"
    MIN_WIDTH = 900

    def preprocess(self, input_path: str, output_path: str) -> dict:
        input_path = Path(input_path)
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        if not input_path.is_file():
            raise FileNotFoundError(f"Image not found: {input_path}")
        if input_path.stat().st_size > OCR_MAX_IMAGE_BYTES:
            raise ValueError(
                f"Image exceeds the {OCR_MAX_IMAGE_BYTES // (1024 * 1024)} MB upload limit."
            )

        image = cv2.imread(str(input_path))
        if image is None:
            raise ValueError(f"Could not read image: {input_path}")

        original_h, original_w = image.shape[:2]
        if original_h * original_w > OCR_MAX_IMAGE_PIXELS:
            raise ValueError(f"Image exceeds the {OCR_MAX_IMAGE_PIXELS:,}-pixel safety limit.")

        scale = 1.0
        largest_side = max(original_w, original_h)
        if largest_side > OCR_PREPROCESS_MAX_SIDE:
            scale = OCR_PREPROCESS_MAX_SIDE / largest_side
            interpolation = cv2.INTER_AREA
        elif original_w < self.MIN_WIDTH:
            scale = self.MIN_WIDTH / original_w
            interpolation = cv2.INTER_CUBIC
        else:
            interpolation = cv2.INTER_LINEAR
        if scale != 1.0:
            image = cv2.resize(
                image,
                (int(original_w * scale), int(original_h * scale)),
                interpolation=interpolation,
            )

        if OCR_PREPROCESS_MODE == "enhanced":
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            gray = clahe.apply(gray)
            gray = cv2.fastNlMeansDenoising(gray, None, 7, 7, 21)
            processed = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        elif OCR_PREPROCESS_MODE == "minimal":
            processed = image
        else:
            raise ValueError(
                f"Unsupported OCR_PREPROCESS_MODE={OCR_PREPROCESS_MODE!r}; "
                "expected 'minimal' or 'enhanced'."
            )

        if not cv2.imwrite(str(output_path), processed):
            raise OSError(f"Could not write processed image: {output_path}")

        h, w = processed.shape[:2]
        return {
            "output_path": str(output_path),
            "width": w,
            "height": h,
            "rotation": 0,
            "scale": round(scale, 4),
            "mode": OCR_PREPROCESS_MODE,
            "preprocess_version": self.VERSION,
        }
