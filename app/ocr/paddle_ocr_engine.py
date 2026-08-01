from paddlex import create_pipeline
import os

from app.config import (
    OCR_DET_MODEL_DIR,
    OCR_DET_LIMIT_SIDE_LEN,
    OCR_DET_MODEL_NAME,
    OCR_MIN_LINE_CONFIDENCE,
    OCR_REC_MODEL_DIR,
    OCR_REC_BATCH_SIZE,
    OCR_USE_GPU,
)
from app.utils.text_normalizer import canonicalize_text


class PaddleOCREngine:
    VERSION = "paddleocr-finetuned-v1"

    def __init__(self) -> None:
        # اولویت با مسیر مدل فاین‌تیون‌شده است
        rec_dir = OCR_REC_MODEL_DIR or "/kaggle/working/output/rec_finetune_inference"
        
        print(f"🚀 در حال بارگذاری پایپ‌لاین OCR با مدل Recognition: {rec_dir}")

        # استفاده از API استاندارد PaddleX v3 که از .predict() و ساختار .json پشتیبانی می‌کند
        self.pipeline = create_pipeline(
            pipeline="OCR",
            text_detection_model_name=OCR_DET_MODEL_NAME or "PP-OCRv4_server_det",
            text_recognition_model_dir=rec_dir,  # 👈 مسیر حیاتی مدل فاین‌تیون‌شده
            text_recognition_batch_size=OCR_REC_BATCH_SIZE or 8,
            device="gpu" if OCR_USE_GPU else "cpu",
            text_det_limit_side_len=OCR_DET_LIMIT_SIDE_LEN or 960,
            text_det_box_thresh=0.5,
            text_det_unclip_ratio=1.7,
            text_rec_score_thresh=OCR_MIN_LINE_CONFIDENCE or 0.5,
        )

    def run(self, image_path: str) -> dict:
        lines = []
        
        # در PaddleX v3، متد predict دقیقاً همان ساختار json["res"] را برمی‌گرداند
        for result in self.pipeline.predict(image_path):
            payload = result.json.get("res", {})
            texts = payload.get("rec_texts") or []
            scores = payload.get("rec_scores") or []
            polygons = payload.get("rec_polys") or payload.get("dt_polys") or []

            for text, confidence, polygon in zip(texts, scores, polygons):
                confidence = float(confidence)
                if confidence < OCR_MIN_LINE_CONFIDENCE:
                    continue
                
                # اطمینان از اینکه مختصات باکس عدد صحیح هستند
                box = [[int(float(point[0])), int(float(point[1]))] for point in polygon]
                
                lines.append(
                    {
                        "text": str(text),
                        "normalized_text": canonicalize_text(str(text)),
                        "confidence": confidence,
                        "box": box,
                    }
                )

        # مرتب‌سازی خطوط از بالا به پایین و چپ به راست
        lines.sort(
            key=lambda line: (
                min(point[1] for point in line["box"]),
                min(point[0] for point in line["box"]),
            )
        )
        
        raw_text = "\n".join(line["text"] for line in lines)
        normalized_text = "\n".join(line["normalized_text"] for line in lines)
        average_confidence = (
            sum(line["confidence"] for line in lines) / len(lines) if lines else 0.0
        )
        
        return {
            "model_version": self.VERSION,
            "raw_text": raw_text,
            "normalized_text": normalized_text,
            "average_confidence": average_confidence,
            "lines": lines,
        }
