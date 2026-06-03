from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

from .dataset import DogBreedDataset, LabelMapping, make_test_dataframe
from .model import build_resnet50, load_checkpoint
from .transforms import build_eval_transform
from .utils import get_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a Kaggle submission CSV.")
    parser.add_argument("--data-dir", type=Path, default=Path("../mycode/4.1"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, default=Path("outputs/submission.csv"))
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--image-size", type=int, default=224)
    return parser.parse_args()


@torch.no_grad()
def main() -> None:
    args = parse_args()
    data_dir = args.data_dir.resolve()
    test_dir = data_dir / "test"
    device = get_device()

    checkpoint = load_checkpoint(str(args.checkpoint), device)
    mapping = LabelMapping.from_json_dict(checkpoint["label_mapping"])
    class_names = [mapping.idx2breed[idx] for idx in range(mapping.num_classes)]

    test_df = make_test_dataframe(test_dir)
    dataset = DogBreedDataset(
        test_df,
        test_dir,
        transform=build_eval_transform(args.image_size),
        has_labels=False,
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)

    model = build_resnet50(num_classes=mapping.num_classes, pretrained=False, freeze_backbone=False)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()

    rows: list[dict[str, object]] = []
    for images, image_ids in loader:
        images = images.to(device)
        probs = model(images).softmax(dim=1).cpu()
        for image_id, prob in zip(image_ids, probs):
            row: dict[str, object] = {"id": image_id}
            row.update({breed: float(prob[idx]) for idx, breed in enumerate(class_names)})
            rows.append(row)

    submission = pd.DataFrame(rows, columns=["id"] + class_names)
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(args.output_csv, index=False)
    print(f"wrote submission: {args.output_csv} rows={len(submission)} classes={len(class_names)}")


if __name__ == "__main__":
    main()
