from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from .dataset import LabelMapping, make_test_dataframe
from .model import build_resnet50, load_checkpoint
from .transforms import build_eval_transform
from .utils import get_device


class InferenceImageDataset(Dataset):
    def __init__(self, image_paths: list[Path], transform) -> None:
        self.image_paths = image_paths
        self.transform = transform

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int):
        path = self.image_paths[idx]
        image = Image.open(path).convert("RGB")
        return self.transform(image), path.stem


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run inference with a trained dog breed classifier.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--image", type=Path, default=None)
    parser.add_argument("--image-dir", type=Path, default=None)
    parser.add_argument("--output-csv", type=Path, default=Path("outputs/predictions.csv"))
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--topk", type=int, default=5)
    return parser.parse_args()


def collect_image_paths(image: Path | None, image_dir: Path | None) -> list[Path]:
    if image is None and image_dir is None:
        raise ValueError("Provide --image or --image-dir.")
    if image is not None:
        return [image]
    assert image_dir is not None
    paths = sorted(image_dir.glob("*.jpg"))
    if not paths:
        raise FileNotFoundError(f"No .jpg images found in {image_dir}")
    return paths


@torch.no_grad()
def main() -> None:
    args = parse_args()
    device = get_device()
    checkpoint = load_checkpoint(str(args.checkpoint), device)
    mapping = LabelMapping.from_json_dict(checkpoint["label_mapping"])

    model = build_resnet50(num_classes=mapping.num_classes, pretrained=False, freeze_backbone=False)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()

    image_paths = collect_image_paths(args.image, args.image_dir)
    dataset = InferenceImageDataset(image_paths, transform=build_eval_transform(args.image_size))
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)

    rows: list[dict[str, object]] = []
    for images, image_ids in loader:
        images = images.to(device)
        logits = model(images)
        probs = logits.softmax(dim=1)
        values, indices = probs.topk(args.topk, dim=1)

        for image_id, top_values, top_indices in zip(image_ids, values.cpu(), indices.cpu()):
            row: dict[str, object] = {"id": image_id}
            for rank, (score, class_idx) in enumerate(zip(top_values.tolist(), top_indices.tolist()), start=1):
                row[f"top{rank}_breed"] = mapping.idx2breed[int(class_idx)]
                row[f"top{rank}_prob"] = float(score)
            rows.append(row)

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output_csv, index=False)
    print(f"wrote predictions: {args.output_csv}")

    if args.image is not None and rows:
        print(rows[0])


if __name__ == "__main__":
    main()
