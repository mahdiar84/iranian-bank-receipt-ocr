import argparse
import hashlib
import json
import shutil
from collections import defaultdict
from pathlib import Path

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
SPLIT_PRIORITY = {"test": 0, "train": 1, "val": 2}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def paired_labels(image_path: Path) -> list[Path]:
    candidates = [
        image_path.with_suffix(".json"),
        image_path.parent / f"{image_path.name}.json",
    ]
    return [path for path in candidates if path.exists()]


def repair(dataset_dir: Path, quarantine_dir: Path, dry_run: bool = False) -> dict:
    groups: dict[str, list[tuple[str, Path]]] = defaultdict(list)
    for split in ("train", "val", "test"):
        split_dir = dataset_dir / split
        if not split_dir.is_dir():
            raise FileNotFoundError(f"Missing dataset split: {split_dir}")
        for image_path in split_dir.rglob("*"):
            if image_path.suffix.lower() in IMAGE_EXTENSIONS:
                groups[sha256_file(image_path)].append((split, image_path))

    actions = []
    for records in groups.values():
        if len({split for split, _ in records}) <= 1:
            continue

        ordered = sorted(
            records,
            key=lambda item: (SPLIT_PRIORITY[item[0]], item[1].name),
        )
        kept_split, kept_path = ordered[0]

        for split, image_path in ordered[1:]:
            destination_dir = quarantine_dir / split
            destination_image = destination_dir / image_path.name
            action = {
                "kept": {"split": kept_split, "path": str(kept_path)},
                "quarantined": {
                    "split": split,
                    "source": str(image_path),
                    "destination": str(destination_image),
                },
            }
            actions.append(action)
            if dry_run:
                continue

            destination_dir.mkdir(parents=True, exist_ok=True)
            shutil.move(str(image_path), str(destination_image))
            for label_path in paired_labels(image_path):
                shutil.move(str(label_path), str(destination_dir / label_path.name))

    return {
        "dataset_dir": str(dataset_dir),
        "quarantine_dir": str(quarantine_dir),
        "dry_run": dry_run,
        "policy": "prefer test, then train, then validation; tie-break by filename",
        "quarantined_images": len(actions),
        "actions": actions,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Quarantine exact cross-split duplicates without deleting data."
    )
    parser.add_argument("--dataset-dir", default="data/clean_dataset")
    parser.add_argument(
        "--quarantine-dir",
        default="data/quarantine_cross_split",
    )
    parser.add_argument("--report", default="outputs/split_repair_report.json")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    report = repair(
        dataset_dir=Path(args.dataset_dir),
        quarantine_dir=Path(args.quarantine_dir),
        dry_run=args.dry_run,
    )
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        f"[OK] {'Would quarantine' if args.dry_run else 'Quarantined'} "
        f"{report['quarantined_images']} images."
    )
    print(f"[OK] Report: {report_path}")


if __name__ == "__main__":
    main()
