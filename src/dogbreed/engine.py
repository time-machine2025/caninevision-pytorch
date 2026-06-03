from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.utils.data import DataLoader

from .utils import AverageMeter, accuracy_topk


@dataclass
class EpochMetrics:
    loss: float
    top1: float
    top5: float


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
    log_interval: int = 20,
) -> EpochMetrics:
    model.train()
    loss_meter = AverageMeter()
    top1_meter = AverageMeter()
    top5_meter = AverageMeter()

    for batch_idx, (images, labels, _) in enumerate(loader, start=1):
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        top1, top5 = accuracy_topk(logits.detach(), labels, topk=(1, 5))
        batch_size = images.size(0)
        loss_meter.update(loss.item(), batch_size)
        top1_meter.update(top1, batch_size)
        top5_meter.update(top5, batch_size)

        if log_interval > 0 and batch_idx % log_interval == 0:
            print(
                f"epoch={epoch} batch={batch_idx}/{len(loader)} "
                f"loss={loss_meter.avg:.4f} top1={top1_meter.avg:.4f} top5={top5_meter.avg:.4f}"
            )

    return EpochMetrics(loss=loss_meter.avg, top1=top1_meter.avg, top5=top5_meter.avg)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> EpochMetrics:
    model.eval()
    loss_meter = AverageMeter()
    top1_meter = AverageMeter()
    top5_meter = AverageMeter()

    for images, labels, _ in loader:
        images = images.to(device)
        labels = labels.to(device)
        logits = model(images)
        loss = criterion(logits, labels)

        top1, top5 = accuracy_topk(logits, labels, topk=(1, 5))
        batch_size = images.size(0)
        loss_meter.update(loss.item(), batch_size)
        top1_meter.update(top1, batch_size)
        top5_meter.update(top5, batch_size)

    return EpochMetrics(loss=loss_meter.avg, top1=top1_meter.avg, top5=top5_meter.avg)
