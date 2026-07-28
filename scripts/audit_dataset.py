import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
SPLITS = ("train", "val", "test")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inspect_label(path: Path) -> str:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return "invalid"

    status = data.get("status")
    if status:
        return str(status)

    fields = data.get("extracted_fields")
    if (
        isinstance(fields, dict)
        and all(value is None for value in fields.values())
        and data.get("raw_text") is None
    ):
        return "legacy_placeholder"
    return "legacy_unknown"


def audit_dataset(dataset_dir: Path) -> dict:
    split_summary = {}
    hashes: dict[str, list[dict]] = defaultdict(list)
    label_statuses = Counter()

    for split in SPLITS:
        split_dir = dataset_dir / split
        if not split_dir.is_dir():
            raise FileNotFoundError(f"Missing dataset split: {split_dir}")

        images = sorted(
            path for path in split_dir.rglob("*") if path.suffix.lower() in IMAGE_EXTENSIONS
        )
        labels = sorted(split_dir.rglob("*.json"))
        split_summary[split] = {"images": len(images), "labels": len(labels)}

        for image_path in images:
            hashes[sha256_file(image_path)].append(
                {"split": split, "path": str(image_path)}
            )
        for label_path in labels:
            label_statuses[inspect_label(label_path)] += 1

    exact_leaks = [
        records
        for records in hashes.values()
        if len({record["split"] for record in records}) > 1
    ]

    return {
        "dataset_dir": str(dataset_dir),
        "splits": split_summary,
        "label_statuses": dict(sorted(label_statuses.items())),
        "exact_cross_split_duplicate_groups": exact_leaks,
        "ready_for_evaluation": (
            not exact_leaks
            and label_statuses.get("invalid", 0) == 0
            and label_statuses.get("legacy_placeholder", 0) == 0
            and label_statuses.get("needs_labeling", 0) == 0
            and sum(label_statuses[status] for status in ("labeled", "verified")) > 0
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Dependency-free dataset label and exact-leakage audit."
    )
    parser.add_argument("--dataset-dir", default="data/clean_dataset")
    parser.add_argument("--report", default="outputs/dataset_audit.json")
    parser.add_argument(
        "--fail-on-not-ready",
        action="store_true",
        help="Exit with status 1 when leakage or unfinished labels are present.",
    )
    args = parser.parse_args()

    report = audit_dataset(Path(args.dataset_dir))
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(json.dumps({key: value for key, value in report.items() if key != "exact_cross_split_duplicate_groups"},
                     ensure_ascii=False, indent=2))
    print(
        "[INFO] Exact cross-split duplicate groups:",
        len(report["exact_cross_split_duplicate_groups"]),
    )
    print(f"[OK] Full report: {report_path}")

    if args.fail_on_not_ready and not report["ready_for_evaluation"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
