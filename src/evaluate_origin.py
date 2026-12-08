"""Evaluate a trained origin classifier on a CSV split."""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import pandas as pd
import timm
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

from config import CSV_ROOT, RESULT_ROOT, WEIGHTS_ROOT


class OriginDataset(Dataset):
    def __init__(self, csv_path: Path, label_to_idx: dict, transform):
        self.frame = pd.read_csv(csv_path)
        self.label_to_idx = label_to_idx
        self.transform = transform

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int):
        row = self.frame.iloc[index]
        with Image.open(row["image_path"]) as image:
            image = image.convert("RGB")
        return self.transform(image), self.label_to_idx[row["label"]]


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate origin-traceability performance.")
    parser.add_argument("--csv", type=Path, default=CSV_ROOT / "test_clear_back.csv")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--label-map", type=Path, default=CSV_ROOT / "label_data" / "label_to_idx.pkl")
    parser.add_argument("--result-root", type=Path, default=RESULT_ROOT / "origin")
    parser.add_argument("--model-name", default="swin_tiny_patch4_window7_224")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    with args.label_map.open("rb") as handle:
        label_to_idx = pickle.load(handle)

    transform = transforms.Compose(
        [
            transforms.Resize(224),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    dataset = OriginDataset(args.csv, label_to_idx, transform)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = timm.create_model(args.model_name, pretrained=False, num_classes=len(label_to_idx))
    model.load_state_dict(torch.load(args.weights, map_location=device, weights_only=True))
    model.to(device).eval()

    labels = []
    predictions = []
    with torch.inference_mode():
        for images, targets in tqdm(loader, desc="origin evaluation"):
            logits = model(images.to(device))
            predictions.extend(logits.argmax(dim=1).cpu().tolist())
            labels.extend(targets.tolist())

    metrics = {
        "accuracy": accuracy_score(labels, predictions),
        "precision_macro": precision_score(labels, predictions, average="macro", zero_division=0),
        "recall_macro": recall_score(labels, predictions, average="macro", zero_division=0),
        "f1_macro": f1_score(labels, predictions, average="macro", zero_division=0),
    }

    args.result_root.mkdir(parents=True, exist_ok=True)
    output = args.result_root / f"{args.csv.stem}_origin_metrics.csv"
    pd.DataFrame([metrics]).to_csv(output, index=False)
    print(metrics)
    print(f"saved: {output}")


if __name__ == "__main__":
    main()
