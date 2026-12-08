"""Native-resolution restoration with overlapping 256 x 256 tiles."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from config import DISTORTED_ROOT, RESTORED_ROOT, WEIGHTS_ROOT
from train_pdla import DenseNetBlockClassifier, PDLAWrapper
from train_restoration import HybridAdaptiveNet


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
TILE_SIZE = 256


def tile_starts(length: int, overlap: int) -> list[int]:
    if length <= TILE_SIZE:
        return [0]
    stride = TILE_SIZE - overlap
    if stride <= 0:
        raise ValueError("Tile overlap must be smaller than 256.")
    starts = list(range(0, length - TILE_SIZE + 1, stride))
    if starts[-1] != length - TILE_SIZE:
        starts.append(length - TILE_SIZE)
    return starts


def blend_window() -> np.ndarray:
    coordinate = (np.arange(TILE_SIZE, dtype=np.float32) + 0.5) / TILE_SIZE
    one_dimensional = 0.1 + 0.9 * np.sin(np.pi * coordinate) ** 2
    return np.outer(one_dimensional, one_dimensional).astype(np.float32)


def load_model(args: argparse.Namespace, device: torch.device) -> HybridAdaptiveNet:
    model_path = (
        args.weights_root
        / "restoration"
        / args.task
        / f"level_{args.level}"
        / "restoration_unet.pth"
    )
    pdla_path = (
        args.weights_root
        / "pdla"
        / args.task
        / f"level_{args.level}"
        / "block_classifier_densenet.pth"
    )
    if not model_path.exists() or not pdla_path.exists():
        raise FileNotFoundError(f"Missing checkpoint(s): {model_path}, {pdla_path}")

    model = HybridAdaptiveNet(num_classes=4, cond_dim=32).to(device)
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    state_dict = checkpoint.get("model", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    model.load_state_dict(state_dict)

    pdla = DenseNetBlockClassifier(num_classes=4).to(device)
    pdla.load_state_dict(torch.load(pdla_path, map_location=device, weights_only=False))
    model.pdla = PDLAWrapper(pdla).to(device).eval()
    return model.eval()


def restore_tiled(
    model: HybridAdaptiveNet,
    image: Image.Image,
    device: torch.device,
    overlap: int,
    tile_batch: int,
    full_depth: bool,
) -> Image.Image:
    width, height = image.size
    if width <= TILE_SIZE or height <= TILE_SIZE:
        resized = image.resize((TILE_SIZE, TILE_SIZE), Image.Resampling.BICUBIC)
        tensor = torch.from_numpy(np.asarray(resized).copy()).permute(2, 0, 1).float() / 255.0
        tensor = tensor.unsqueeze(0).to(device)
        with torch.inference_mode():
            _, _, prediction = model(
                tensor,
                force_full_depth=full_depth,
                target_levels=None,
                use_gt_for_exit=False,
                mode="full" if full_depth else "masked_threshold",
            )
        array = prediction[0].clamp(0, 1).cpu().numpy().transpose(1, 2, 0)
        output = Image.fromarray((array * 255).astype(np.uint8))
        return output.resize((width, height), Image.Resampling.LANCZOS)

    starts_y = tile_starts(height, overlap)
    starts_x = tile_starts(width, overlap)
    positions = []
    tiles = []
    for top in starts_y:
        for left in starts_x:
            crop = image.crop((left, top, left + TILE_SIZE, top + TILE_SIZE))
            array = np.asarray(crop).copy()
            tiles.append(torch.from_numpy(array).permute(2, 0, 1).float() / 255.0)
            positions.append((top, left))

    window = blend_window()
    accumulator = np.zeros((height, width, 3), dtype=np.float32)
    weights = np.zeros((height, width, 1), dtype=np.float32)
    for start in range(0, len(tiles), tile_batch):
        batch = torch.stack(tiles[start : start + tile_batch]).to(device)
        with torch.inference_mode():
            _, _, prediction = model(
                batch,
                force_full_depth=full_depth,
                target_levels=None,
                use_gt_for_exit=False,
                mode="full" if full_depth else "masked_threshold",
            )
        prediction = prediction.clamp(0, 1).cpu().numpy().transpose(0, 2, 3, 1)
        prediction *= 255.0
        for offset, (top, left) in enumerate(positions[start : start + tile_batch]):
            accumulator[top : top + TILE_SIZE, left : left + TILE_SIZE] += (
                prediction[offset] * window[..., None]
            )
            weights[top : top + TILE_SIZE, left : left + TILE_SIZE, 0] += window

    restored = np.clip(accumulator / np.maximum(weights, 1e-6), 0, 255)
    return Image.fromarray(np.round(restored).astype(np.uint8))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run native-resolution tiled inference.")
    parser.add_argument("--task", choices=["blur", "overexposure"], required=True)
    parser.add_argument("--level", type=int, choices=[2, 3, 4, 5], required=True)
    parser.add_argument("--input-root", type=Path, default=DISTORTED_ROOT)
    parser.add_argument("--weights-root", type=Path, default=WEIGHTS_ROOT)
    parser.add_argument("--output-root", type=Path, default=RESTORED_ROOT)
    parser.add_argument("--overlap", type=int, default=64)
    parser.add_argument("--tile-batch", type=int, default=8)
    parser.add_argument("--full-depth", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args, device)
    source_root = args.input_root / args.task / f"level_{args.level}"
    target_root = args.output_root / args.task / f"level_{args.level}"
    if not source_root.exists():
        raise FileNotFoundError(source_root)

    image_paths = sorted(
        path
        for path in source_root.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    for source_path in tqdm(image_paths, desc=f"{args.task}/Level {args.level - 1}"):
        with Image.open(source_path) as image:
            restored = restore_tiled(
                model,
                image.convert("RGB"),
                device,
                overlap=args.overlap,
                tile_batch=args.tile_batch,
                full_depth=args.full_depth,
            )
        target_path = target_root / source_path.relative_to(source_root)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        restored.save(target_path, quality=100)


if __name__ == "__main__":
    main()
