from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from .dataset import DogBreedDataset, load_labels, stratified_train_valid_split
from .engine import evaluate, train_one_epoch
from .model import build_resnet50, trainable_parameters
from .transforms import build_eval_transform, build_train_transform
from .utils import ensure_dir, get_device, save_json, seed_everything


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a ResNet50 dog breed classifier.")
    parser.add_argument("--data-dir", type=Path, default=Path("../mycode/4.1"))
    parser.add_argument("--labels-csv", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/resnet50"))
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--valid-size", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--unfreeze-layer4", action="store_true")
    parser.add_argument("--log-interval", type=int, default=20)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-valid-samples", type=int, default=None)
    return parser.parse_args()


def serialize_args(args: argparse.Namespace) -> dict[str, Any]:
    serialized: dict[str, Any] = {}
    for key, value in vars(args).items():
        if isinstance(value, Path):
            serialized[key] = str(value)
        else:
            serialized[key] = value
    return serialized


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)

    data_dir = args.data_dir.resolve()
    labels_csv = args.labels_csv or data_dir / "labels.csv"
    train_dir = data_dir / "train"
    output_dir = ensure_dir(args.output_dir)
    checkpoint_dir = ensure_dir(output_dir / "checkpoints")
    log_dir = ensure_dir(output_dir / "tensorboard")

    labels_df, mapping = load_labels(labels_csv)
    train_df, valid_df = stratified_train_valid_split(labels_df, args.valid_size, args.seed)
    if args.max_train_samples is not None:
        train_df = train_df.head(args.max_train_samples).reset_index(drop=True)
    if args.max_valid_samples is not None:
        valid_df = valid_df.head(args.max_valid_samples).reset_index(drop=True)
    save_json(mapping.to_json_dict(), output_dir / "label_mapping.json")

    train_dataset = DogBreedDataset(
        train_df,
        train_dir,
        transform=build_train_transform(args.image_size),
    )
    valid_dataset = DogBreedDataset(
        valid_df,
        train_dir,
        transform=build_eval_transform(args.image_size),
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    valid_loader = DataLoader(
        valid_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    device = get_device()
    print(f"data_dir={data_dir}")
    print(f"train={len(train_dataset)} valid={len(valid_dataset)} classes={mapping.num_classes}")
    print(f"device={device}")

    model = build_resnet50(
        num_classes=mapping.num_classes,
        pretrained=not args.no_pretrained,
        freeze_backbone=True,
        unfreeze_layer4=args.unfreeze_layer4,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        trainable_parameters(model),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    best_top1 = -1.0
    history: list[dict[str, float | int]] = []

    with SummaryWriter(log_dir=str(log_dir)) as writer:
        for epoch in range(1, args.epochs + 1):
            train_metrics = train_one_epoch(
                model,
                train_loader,
                criterion,
                optimizer,
                device,
                epoch,
                log_interval=args.log_interval,
            )
            valid_metrics = evaluate(model, valid_loader, criterion, device)

            row = {
                "epoch": epoch,
                "train_loss": train_metrics.loss,
                "train_top1": train_metrics.top1,
                "train_top5": train_metrics.top5,
                "valid_loss": valid_metrics.loss,
                "valid_top1": valid_metrics.top1,
                "valid_top5": valid_metrics.top5,
            }
            history.append(row)

            writer.add_scalar("loss/train", train_metrics.loss, epoch)
            writer.add_scalar("loss/valid", valid_metrics.loss, epoch)
            writer.add_scalar("accuracy_top1/train", train_metrics.top1, epoch)
            writer.add_scalar("accuracy_top1/valid", valid_metrics.top1, epoch)
            writer.add_scalar("accuracy_top5/train", train_metrics.top5, epoch)
            writer.add_scalar("accuracy_top5/valid", valid_metrics.top5, epoch)

            print(
                f"epoch={epoch} "
                f"train_loss={train_metrics.loss:.4f} train_top1={train_metrics.top1:.4f} "
                f"valid_loss={valid_metrics.loss:.4f} valid_top1={valid_metrics.top1:.4f}"
            )

            checkpoint = {
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "num_classes": mapping.num_classes,
                "label_mapping": mapping.to_json_dict(),
                "args": serialize_args(args),
                "metrics": row,
            }
            torch.save(checkpoint, checkpoint_dir / "last.pt")

            if valid_metrics.top1 > best_top1:
                best_top1 = valid_metrics.top1
                torch.save(checkpoint, checkpoint_dir / "best.pt")
                print(f"saved new best checkpoint: top1={best_top1:.4f}")

    save_json({"history": history, "best_top1": best_top1}, output_dir / "metrics.json")


if __name__ == "__main__":
    main()
