import os
from paddleocr import PaddleOCR
from app.config import (
    OCR_DET_MODEL_DIR,
    OCR_DET_LIMIT_SIDE_LEN,
    OCR_MIN_LINE_CONFIDENCE,
    OCR_REC_MODEL_DIR,
    OCR_REC_BATCH_SIZE,
    OCR_USE_GPU,
)
from app.utils.text_normalizer import canonicalize_text

class PaddleOCREngine:
    VERSION = "paddleocr-finetuned-v1"

    def __init__(self) -> None:
        # اولویت مطلق با مسیر مدل فاین‌تیون‌شده‌ی شماست
        rec_dir = OCR_REC_MODEL_DIR or "/kaggle/working/output/rec_finetune_inference"
        dict_path = "/kaggle/working/finetune_data/persian_dict.txt"
        
        print(f"🚀 در حال بارگذاری مدل فاین‌تیون‌شده از: {rec_dir}")
        
        # استفاده از کلاس استاندارد PaddleOCR که از دانلود جلوگیری می‌کند
        self.ocr = PaddleOCR(
            use_angle_cls=True,
            lang="ar",
            rec_model_dir=rec_dir,               # 👈 مسیر مدل فاین‌تیون‌شده
            rec_char_dict_path=dict_path,        # 👈 دیکشنری فارسی
            rec_batch_size=OCR_REC_BATCH_SIZE or 8,
            use_gpu=OCR_USE_GPU,
            show_log=False                       # خاموش کردن لاگ‌های اضافی
        )
        print("✅ مدل با موفقیت و بدون دانلود اضافی بارگذاری شد!")

    def run(self, image_path: str) -> dict:
        lines = []
        
        # اجرای مدل (خروجی به صورت لیست است، نه آبجکت json)
        result = self.ocr.ocr(image_path, cls=True)
        
        if result and result[0]:
            for line in result[0]:
                # ساختار خروجی PaddleOCR: [ [box_coordinates], (text, confidence) ]
                box = line[0]
                text = line[1][0]
                confidence = float(line[1][1])
                
                if confidence >= OCR_MIN_LINE_CONFIDENCE:
                    lines.append({
                        "text": str(text),
                        "normalized_text": canonicalize_text(str(text)),
                        "confidence": confidence,
                        "box": [[int(float(p[0])), int(float(p[1]))] for p in box],
                    })

        # مرتب‌سازی خطوط از بالا به پایین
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
