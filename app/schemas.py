from typing import Any, List, Optional

from pydantic import BaseModel, ConfigDict, Field


class OCRLine(BaseModel):
    text: str
    normalized_text: str
    confidence: float
    box: List[List[int]]


class ExtractedField(BaseModel):
    value: Optional[Any] = None
    confidence: float = 0.0
    source_text: Optional[str] = None
    method: Optional[str] = None


class ExtractedFields(BaseModel):
    bank_name: ExtractedField = Field(default_factory=ExtractedField)
    amount: ExtractedField = Field(default_factory=ExtractedField)
    currency: ExtractedField = Field(default_factory=ExtractedField)
    date: ExtractedField = Field(default_factory=ExtractedField)
    tracking_number: ExtractedField = Field(default_factory=ExtractedField)


class TemplateMatch(BaseModel):
    bank: str = "unknown"
    confidence: float = 0.0
    matched_keyword: Optional[str] = None


class QualityAssessment(BaseModel):
    score: float = 0.0
    needs_review: bool = True
    reasons: List[str] = Field(default_factory=list)
    required_fields_present: int = 0
    required_fields_total: int = 4


class OCRResult(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    model_version: str
    preprocess_version: str
    raw_text: str
    normalized_text: str
    average_confidence: float
    lines: List[OCRLine]
    fields: ExtractedFields
    template_match: TemplateMatch = Field(default_factory=TemplateMatch)
    quality: QualityAssessment = Field(default_factory=QualityAssessment)
    warnings: List[str] = Field(default_factory=list)
