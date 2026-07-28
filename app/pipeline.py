import tempfile
import threading
from pathlib import Path

from app.classification.template_classifier import TemplateClassifier
from app.config import OCR_SAVE_PROCESSED, PROCESSED_DIR
from app.extraction.field_extractor import FieldExtractor
from app.preprocessing.image_preprocessor import ImagePreprocessor
from app.ocr.paddle_ocr_engine import PaddleOCREngine
from app.quality.assessor import QualityAssessor
from app.schemas import ExtractedField, OCRResult, TemplateMatch


class OCRPipeline:
    def __init__(self) -> None:
        self.preprocessor = ImagePreprocessor()
        self.ocr_engine = PaddleOCREngine()
        self.extractor = FieldExtractor()
        self.classifier = TemplateClassifier()
        self.quality_assessor = QualityAssessor()
        self._inference_lock = threading.Lock()

    def process_receipt(self, image_path: str) -> dict:
        image_path = Path(image_path)
        if not image_path.is_file():
            raise FileNotFoundError(f"Image not found: {image_path}")

        if OCR_SAVE_PROCESSED:
            processed_path = PROCESSED_DIR / f"{image_path.stem}_processed.jpg"
            cleanup = False
        else:
            temporary = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
            temporary.close()
            processed_path = Path(temporary.name)
            cleanup = True

        try:
            preprocess_info = self.preprocessor.preprocess(
                input_path=str(image_path),
                output_path=str(processed_path),
            )
            with self._inference_lock:
                ocr_data = self.ocr_engine.run(str(processed_path))
        finally:
            if cleanup:
                processed_path.unlink(missing_ok=True)

        classification = self.classifier.classify(ocr_data["lines"])
        fields = self.extractor.extract(
            raw_text=ocr_data["raw_text"],
            normalized_text=ocr_data["normalized_text"],
            lines=ocr_data["lines"],
        )

        # If the extractor didn't find a bank name via its own keyword pass
        # but the (more thorough, position-weighted) classifier did, use it.
        if fields.bank_name.value is None and classification.bank != "unknown":
            fields.bank_name = ExtractedField(
                value=classification.bank,
                confidence=classification.confidence,
                source_text=classification.matched_keyword,
                method="template_classifier",
            )

        quality = self.quality_assessor.assess(
            average_confidence=ocr_data["average_confidence"],
            line_count=len(ocr_data["lines"]),
            fields=fields,
        )
        result = OCRResult(
            model_version=ocr_data["model_version"],
            preprocess_version=preprocess_info["preprocess_version"],
            raw_text=ocr_data["raw_text"],
            normalized_text=ocr_data["normalized_text"],
            average_confidence=ocr_data["average_confidence"],
            lines=ocr_data["lines"],
            fields=fields,
            template_match=TemplateMatch(
                bank=classification.bank,
                confidence=classification.confidence,
                matched_keyword=classification.matched_keyword,
            ),
            quality=quality,
            warnings=quality.reasons,
        )

        return result.model_dump()
