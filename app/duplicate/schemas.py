from typing import List, Optional
from pydantic import BaseModel, Field


class DuplicateMatch(BaseModel):
    receipt_id: str
    score: float
    decision: str
    components: dict
    reasons: List[str]


class DuplicateCheckResult(BaseModel):
    receipt_id: str
    sha256: str
    phash: str
    decision: str
    best_match: Optional[DuplicateMatch] = None
    all_matches: List[DuplicateMatch] = Field(default_factory=list)
