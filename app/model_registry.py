"""
Lightweight model version registry.

Every time you evaluate a model (baseline or a fine-tuned checkpoint)
against your labeled test set, register the result here. This gives
you a running history to compare checkpoints against instead of
trusting a single run's numbers.

Not a database - just an append-only JSON file. Swap for a proper table
once Person 1's Postgres schema exists; the `register()` call is the
only integration point.
"""

import json
from datetime import datetime, timezone
from pathlib import Path


class ModelRegistry:
    def __init__(self, registry_path: str | Path = "outputs/model_registry.json"):
        self.registry_path = Path(registry_path)
        if not self.registry_path.exists():
            self.registry_path.parent.mkdir(parents=True, exist_ok=True)
            self._write([])

    def register(
        self,
        model_version: str,
        preprocess_version: str,
        metrics: dict,
        notes: str = "",
    ) -> dict:
        entry = {
            "model_version": model_version,
            "preprocess_version": preprocess_version,
            "metrics": metrics,
            "notes": notes,
            "registered_at": datetime.now(timezone.utc).isoformat(),
        }
        entries = self.all_entries()
        entries.append(entry)
        self._write(entries)
        return entry

    def all_entries(self) -> list[dict]:
        with open(self.registry_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def best(self, metric_key: str = "field_accuracy_overall", higher_is_better: bool = True) -> dict | None:
        entries = self.all_entries()
        if not entries:
            return None
        key_fn = lambda e: e["metrics"].get(metric_key, float("-inf") if higher_is_better else float("inf"))
        return max(entries, key=key_fn) if higher_is_better else min(entries, key=key_fn)

    def _write(self, entries: list[dict]) -> None:
        with open(self.registry_path, "w", encoding="utf-8") as f:
            json.dump(entries, f, ensure_ascii=False, indent=2)
