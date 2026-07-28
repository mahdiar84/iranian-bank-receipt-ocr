from paddleocr import PaddleOCR

from app.config import (
    OCR_DET_MODEL_DIR,
    OCR_DET_LIMIT_SIDE_LEN,
    OCR_DET_MODEL_NAME,
    OCR_MIN_LINE_CONFIDENCE,
    OCR_REC_MODEL_DIR,
    OCR_REC_MODEL_NAME,
    OCR_REC_BATCH_SIZE,
    OCR_USE_GPU,
)
from app.utils.text_normalizer import canonicalize_text


class PaddleOCREngine:
    VERSION = "paddleocr-v5-arabic-mobile-v1"

    def __init__(self) -> None:
        options = {
            "text_detection_model_name": OCR_DET_MODEL_NAME,
            "text_recognition_model_name": OCR_REC_MODEL_NAME,
            "text_recognition_batch_size": OCR_REC_BATCH_SIZE,
            "use_doc_orientation_classify": False,
            "use_doc_unwarping": False,
            "use_textline_orientation": False,
            "text_det_box_thresh": 0.5,
            "text_det_unclip_ratio": 1.7,
            "text_det_limit_side_len": OCR_DET_LIMIT_SIDE_LEN,
            "text_det_limit_type": "max",
            "text_rec_score_thresh": OCR_MIN_LINE_CONFIDENCE,
            "device": "gpu" if OCR_USE_GPU else "cpu",
        }
        if OCR_DET_MODEL_DIR:
            options["text_detection_model_dir"] = OCR_DET_MODEL_DIR
        if OCR_REC_MODEL_DIR:
            options["text_recognition_model_dir"] = OCR_REC_MODEL_DIR
        self.ocr = PaddleOCR(**options)

    def run(self, image_path: str) -> dict:
        lines = []
        for result in self.ocr.predict(image_path):
            payload = result.json["res"]
            texts = payload.get("rec_texts") or []
            scores = payload.get("rec_scores") or []
            polygons = payload.get("rec_polys") or payload.get("dt_polys") or []

            for text, confidence, polygon in zip(texts, scores, polygons):
                confidence = float(confidence)
                if confidence < OCR_MIN_LINE_CONFIDENCE:
                    continue
                box = [[int(point[0]), int(point[1])] for point in polygon]
                lines.append(
                    {
                        "text": str(text),
                        "normalized_text": canonicalize_text(str(text)),
                        "confidence": confidence,
                        "box": box,
                    }
                )

        lines.sort(
            key=lambda line: (
                min(point[1] for point in line["box"]),
                -max(point[0] for point in line["box"]),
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
