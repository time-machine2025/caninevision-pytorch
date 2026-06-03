from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .dataset import DogBreedDataset, load_labels, stratified_train_valid_split
from .model import build_resnet50, load_checkpoint
from .transforms import build_eval_transform
from .utils import ensure_dir, get_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract intermediate ResNet features with a forward hook.")
    parser.add_argument("--data-dir", type=Path, default=Path("../mycode/4.1"))
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--split", choices=["train", "valid"], default="valid")
    parser.add_argument("--layer", choices=["avgpool_input", "avgpool_output"], default="avgpool_output")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/features"))
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--valid-size", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=2)
    return parser.parse_args()


@torch.no_grad()
def main() -> None:
    args = parse_args()
    data_dir = args.data_dir.resolve()
    labels_df, mapping = load_labels(data_dir / "labels.csv")
    train_df, valid_df = stratified_train_valid_split(labels_df, args.valid_size, args.seed)
    selected_df = train_df if args.split == "train" else valid_df

    dataset = DogBreedDataset(
        selected_df,
        data_dir / "train",
        transform=build_eval_transform(args.image_size),
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    device = get_device()
    if args.checkpoint is not None:
        checkpoint = load_checkpoint(str(args.checkpoint), device)
        model_mapping = checkpoint.get("label_mapping")
        if model_mapping is not None:
            mapping = mapping.from_json_dict(model_mapping)
        model = build_resnet50(num_classes=mapping.num_classes, pretrained=False, freeze_backbone=False)
        model.load_state_dict(checkpoint["model_state"])
    else:
        model = build_resnet50(num_classes=mapping.num_classes, pretrained=True, freeze_backbone=True)

    model.to(device)
    model.eval()

    feature_batches: list[torch.Tensor] = []

    def hook(_module, inputs, output):
        tensor = inputs[0] if args.layer == "avgpool_input" else output
        feature_batches.append(tensor.detach().cpu())

    handle = model.avgpool.register_forward_hook(hook)

    image_ids: list[str] = []
    labels: list[int] = []
    try:
        for images, batch_labels, batch_ids in loader:
            image_ids.extend(list(batch_ids))
            labels.extend([int(x) for x in batch_labels.tolist()])
            _ = model(images.to(device))
    finally:
        handle.remove()

    features = torch.cat(feature_batches, dim=0).numpy()
    features = features.reshape(features.shape[0], -1)

    output_dir = ensure_dir(args.output_dir)
    np.save(output_dir / f"{args.split}_{args.layer}_features.npy", features)
    np.save(output_dir / f"{args.split}_labels.npy", np.array(labels, dtype=np.int64))
    np.savetxt(output_dir / f"{args.split}_ids.txt", np.array(image_ids, dtype=str), fmt="%s")
    print(f"features shape={features.shape}")
    print(f"wrote features to {output_dir}")


if __name__ == "__main__":
    main()
