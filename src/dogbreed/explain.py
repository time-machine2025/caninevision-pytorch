from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .dataset import LabelMapping
from .model import build_resnet50, load_checkpoint
from .transforms import build_eval_transform
from .utils import ensure_dir, get_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a Grad-CAM style explanation for one image.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/explanations"))
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--target-class", type=int, default=None)
    parser.add_argument("--alpha", type=float, default=0.45)
    return parser.parse_args()


def normalize_cam(cam: torch.Tensor) -> torch.Tensor:
    cam = cam - cam.min()
    denom = cam.max().clamp_min(1e-8)
    return cam / denom


def make_heatmap(cam: np.ndarray) -> Image.Image:
    cam = np.clip(cam, 0.0, 1.0)
    red = (255 * cam).astype(np.uint8)
    green = (180 * np.maximum(cam - 0.35, 0) / 0.65).clip(0, 180).astype(np.uint8)
    blue = np.zeros_like(red, dtype=np.uint8)
    alpha = (255 * cam).astype(np.uint8)
    rgba = np.stack([red, green, blue, alpha], axis=-1)
    return Image.fromarray(rgba, mode="RGBA")


def overlay_heatmap(image: Image.Image, heatmap: Image.Image, alpha: float) -> Image.Image:
    image = image.convert("RGBA")
    heatmap = heatmap.resize(image.size, Image.Resampling.BILINEAR)
    heatmap_array = np.array(heatmap).astype(np.float32)
    heatmap_array[..., 3] = heatmap_array[..., 3] * alpha
    heatmap = Image.fromarray(heatmap_array.astype(np.uint8), mode="RGBA")
    return Image.alpha_composite(image, heatmap).convert("RGB")


def main() -> None:
    args = parse_args()
    device = get_device()
    checkpoint = load_checkpoint(str(args.checkpoint), device)
    mapping = LabelMapping.from_json_dict(checkpoint["label_mapping"])

    model = build_resnet50(num_classes=mapping.num_classes, pretrained=False, freeze_backbone=False)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()

    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    def forward_hook(_module, _inputs, output):
        activations.append(output)

    def backward_hook(_module, _grad_input, grad_output):
        gradients.append(grad_output[0])

    forward_handle = model.layer4.register_forward_hook(forward_hook)
    backward_handle = model.layer4.register_full_backward_hook(backward_hook)

    original = Image.open(args.image).convert("RGB")
    image_tensor = build_eval_transform(args.image_size)(original).unsqueeze(0).to(device)

    try:
        logits = model(image_tensor)
        probs = logits.softmax(dim=1)
        pred_idx = int(probs.argmax(dim=1).item())
        target_idx = pred_idx if args.target_class is None else args.target_class
        score = logits[0, target_idx]

        model.zero_grad(set_to_none=True)
        score.backward()

        act = activations[-1].detach()
        grad = gradients[-1].detach()
    finally:
        forward_handle.remove()
        backward_handle.remove()

    weights = grad.mean(dim=(2, 3), keepdim=True)
    cam = (weights * act).sum(dim=1, keepdim=True)
    cam = F.relu(cam)
    cam = F.interpolate(cam, size=(args.image_size, args.image_size), mode="bilinear", align_corners=False)
    cam = normalize_cam(cam[0, 0]).cpu().numpy()

    output_dir = ensure_dir(args.output_dir)
    heatmap = make_heatmap(cam)
    overlay = overlay_heatmap(original, heatmap, args.alpha)

    stem = args.image.stem
    heatmap_path = output_dir / f"{stem}_heatmap.png"
    overlay_path = output_dir / f"{stem}_gradcam.png"
    heatmap.resize(original.size, Image.Resampling.BILINEAR).save(heatmap_path)
    overlay.save(overlay_path)

    pred_prob = float(probs[0, pred_idx].detach().cpu())
    print(f"predicted={mapping.idx2breed[pred_idx]} prob={pred_prob:.4f}")
    print(f"target={mapping.idx2breed[target_idx]} class_idx={target_idx}")
    print(f"wrote heatmap: {heatmap_path}")
    print(f"wrote overlay: {overlay_path}")


if __name__ == "__main__":
    main()
