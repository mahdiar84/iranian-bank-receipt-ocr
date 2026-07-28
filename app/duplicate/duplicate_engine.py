"""
Duplicate engine.

Ties hashing.py + scoring.py together and persists what it has seen so
far in a local JSON "ledger" file - deliberately storage-agnostic so
Person 1 can later swap `JsonLedger` for a Postgres-backed store without
touching the scoring logic. Everything below only depends on a simple
interface: `all_records()`, `add_record()`.

Usage:
    engine = DuplicateEngine(ledger_path="duplicate_ledger.json")
    result = engine.check(image_path="receipt_1025.jpg", ocr_result=pipeline_output)
    if result.decision == "not_duplicate":
        engine.register(image_path="receipt_1025.jpg", ocr_result=pipeline_output,
                         receipt_id="receipt_1025")
"""

import json
import uuid
from pathlib import Path

from app.duplicate.hashing import sha256_file, dhash
from app.duplicate.scoring import score_pair, ScoringWeights, ScoringThresholds, DuplicateDecision
from app.duplicate.schemas import DuplicateCheckResult, DuplicateMatch


class JsonLedger:
    """Flat-file store of every receipt we've processed. Good enough for
    a single-machine / low-volume setup; swap for Postgres later."""

    def __init__(self, ledger_path: str | Path):
        self.ledger_path = Path(ledger_path)
        if not self.ledger_path.exists():
            self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
            self._write([])

    def all_records(self) -> list[dict]:
        with open(self.ledger_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def add_record(self, record: dict) -> None:
        records = self.all_records()
        records.append(record)
        self._write(records)

    def _write(self, records: list[dict]) -> None:
        with open(self.ledger_path, "w", encoding="utf-8") as f:
            json.dump(records, f, ensure_ascii=False, indent=2)


class DuplicateEngine:
    VERSION = "duplicate-engine-v1"

    def __init__(
        self,
        ledger_path: str | Path = "outputs/duplicate_ledger.json",
        weights: ScoringWeights = None,
        thresholds: ScoringThresholds = None,
    ):
        self.ledger = JsonLedger(ledger_path)
        self.weights = weights or ScoringWeights()
        self.thresholds = thresholds or ScoringThresholds()

    def _build_record(self, image_path: str, ocr_result: dict, receipt_id: str) -> dict:
        return {
            "receipt_id": receipt_id,
            "image_path": str(image_path),
            "sha256": sha256_file(image_path),
            "phash": dhash(image_path),
            "normalized_text": ocr_result.get("normalized_text", ""),
            "fields": {
                name: {"value": data.get("value")}
                for name, data in (ocr_result.get("fields") or {}).items()
            },
        }

    def check(self, image_path: str, ocr_result: dict, receipt_id: str = None) -> DuplicateCheckResult:
        """
        Compare a new receipt against every receipt already registered.
        Does NOT add it to the ledger - call `register()` separately once
        you've decided (e.g. after a human confirms "not a duplicate").
        """
        receipt_id = receipt_id or str(uuid.uuid4())
        candidate = self._build_record(image_path, ocr_result, receipt_id)

        matches: list[DuplicateMatch] = []
        for existing in self.ledger.all_records():
            breakdown = score_pair(candidate, existing, self.weights, self.thresholds)
            if breakdown.decision != DuplicateDecision.NOT_DUPLICATE:
                matches.append(
                    DuplicateMatch(
                        receipt_id=existing["receipt_id"],
                        score=breakdown.total_score,
                        decision=breakdown.decision.value,
                        components=breakdown.to_dict()["components"],
                        reasons=breakdown.reasons,
                    )
                )

        matches.sort(key=lambda m: m.score, reverse=True)
        best = matches[0] if matches else None

        overall_decision = best.decision if best else DuplicateDecision.NOT_DUPLICATE.value

        return DuplicateCheckResult(
            receipt_id=receipt_id,
            sha256=candidate["sha256"],
            phash=candidate["phash"],
            decision=overall_decision,
            best_match=best,
            all_matches=matches,
        )

    def register(self, image_path: str, ocr_result: dict, receipt_id: str = None) -> str:
        """Add a receipt to the ledger so future checks compare against it."""
        receipt_id = receipt_id or str(uuid.uuid4())
        record = self._build_record(image_path, ocr_result, receipt_id)
        self.ledger.add_record(record)
        return receipt_id
