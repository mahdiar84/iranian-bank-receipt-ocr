import argparse
from pathlib import Path


def select_evenly_spaced(images: list[Path], count: int) -> list[Path]:
    if count <= 0 or count >= len(images):
        return images
    indices = {
        round(index * (len(images) - 1) / (count - 1))
        for index in range(count)
    }
    return [images[index] for index in sorted(indices)]


def stage_split(source_dir: Path, target_dir: Path, count: int) -> int:
    images = sorted(source_dir.glob("*.jpg"))
    if not images:
        raise ValueError(f"No JPG images found in {source_dir}")

    target_dir.mkdir(parents=True, exist_ok=True)
    selected = select_evenly_spaced(images, count)
    for image in selected:
        link = target_dir / image.name
        if link.exists() or link.is_symlink():
            continue
        link.symlink_to(image.resolve())
    return len(selected)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage deterministic receipt subsets for the self-training experiment."
    )
    parser.add_argument("--dataset-dir", default="data/clean_dataset")
    parser.add_argument("--output-dir", default="training/selftrain_v1")
    parser.add_argument("--train-count", type=int, default=250)
    parser.add_argument("--val-count", type=int, default=50)
    args = parser.parse_args()

    dataset_dir = Path(args.dataset_dir)
    output_dir = Path(args.output_dir)
    train_count = stage_split(
        dataset_dir / "train",
        output_dir / "train_images",
        args.train_count,
    )
    val_count = stage_split(
        dataset_dir / "val",
        output_dir / "val_images",
        args.val_count,
    )
    print(f"[OK] Staged {train_count} train and {val_count} validation images.")


if __name__ == "__main__":
    main()
