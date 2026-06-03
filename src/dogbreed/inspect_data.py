from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import pandas as pd
from PIL import Image

from .utils import save_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect the Dog Breed Identification data layout.")
    parser.add_argument("--data-dir", type=Path, default=Path("../mycode/4.1"))
    parser.add_argument("--sample-images", type=int, default=200)
    parser.add_argument("--output-json", type=Path, default=Path("outputs/data_report.json"))
    return parser.parse_args()


def inspect_image_sizes(paths: list[Path], sample_size: int) -> dict[str, object]:
    sampled = paths[:sample_size]
    sizes: Counter[str] = Counter()
    modes: Counter[str] = Counter()
    unreadable: list[str] = []

    for path in sampled:
        try:
            with Image.open(path) as image:
                sizes[f"{image.width}x{image.height}"] += 1
                modes[image.mode] += 1
        except Exception:
            unreadable.append(str(path))

    return {
        "sampled": len(sampled),
        "most_common_sizes": sizes.most_common(10),
        "modes": dict(modes),
        "unreadable": unreadable[:20],
        "unreadable_count": len(unreadable),
    }


def main() -> None:
    args = parse_args()
    data_dir = args.data_dir.resolve()
    labels_csv = data_dir / "labels.csv"
    train_dir = data_dir / "train"
    test_dir = data_dir / "test"

    if not labels_csv.exists():
        raise FileNotFoundError(f"Missing labels.csv: {labels_csv}")
    if not train_dir.exists():
        raise FileNotFoundError(f"Missing train directory: {train_dir}")
    if not test_dir.exists():
        raise FileNotFoundError(f"Missing test directory: {test_dir}")

    labels_df = pd.read_csv(labels_csv)
    train_paths = sorted(train_dir.glob("*.jpg"))
    test_paths = sorted(test_dir.glob("*.jpg"))

    label_ids = set(labels_df["id"].astype(str))
    train_ids = set(path.stem for path in train_paths)
    test_ids = set(path.stem for path in test_paths)
    class_counts = labels_df["breed"].value_counts().sort_index()

    report = {
        "data_dir": str(data_dir),
        "num_label_rows": int(len(labels_df)),
        "num_classes": int(labels_df["breed"].nunique()),
        "num_train_images": len(train_paths),
        "num_test_images": len(test_paths),
        "missing_train_images": sorted(label_ids - train_ids)[:50],
        "missing_train_images_count": len(label_ids - train_ids),
        "orphan_train_images": sorted(train_ids - label_ids)[:50],
        "orphan_train_images_count": len(train_ids - label_ids),
        "train_test_id_overlap_count": len(train_ids & test_ids),
        "class_count_min": int(class_counts.min()),
        "class_count_max": int(class_counts.max()),
        "class_count_mean": float(class_counts.mean()),
        "least_common_classes": class_counts.head(10).to_dict(),
        "most_common_classes": class_counts.tail(10).to_dict(),
        "train_image_sample": inspect_image_sizes(train_paths, args.sample_images),
        "test_image_sample": inspect_image_sizes(test_paths, args.sample_images),
    }

    save_json(report, args.output_json)
    print(f"classes={report['num_classes']} labels={report['num_label_rows']}")
    print(f"train_images={report['num_train_images']} test_images={report['num_test_images']}")
    print(f"missing_train_images={report['missing_train_images_count']}")
    print(f"orphan_train_images={report['orphan_train_images_count']}")
    print(f"wrote report: {args.output_json}")


if __name__ == "__main__":
    main()
