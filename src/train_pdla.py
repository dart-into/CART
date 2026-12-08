"""
块级失真程度评估（PDLA）——DenseNet 版本

与失真类型判别、图像级失真等级判别保持骨干网络一致，均使用 DenseNet-121
（ImageNet 预训练）。输入256×256失真图像，取骨干网络8×8的深层特征图，
经1×1卷积输出8×8×4的块级等级预测，与由SSIM生成的4级块级标签做交叉熵监督。

用法：
    python train_block_classifier_densenet.py --task overexposure --level 3
    python train_block_classifier_densenet.py --task blur --level 2
"""

import argparse
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import models, transforms
from tqdm import tqdm

import utils.datasets
from config import CHECKPOINT_ROOT, CLEAN_ROOT, DISTORTED_ROOT, LABEL_ROOT, ensure_output_dirs
from utils.data_utils import build_pairs_by_level
from utils.datasets import RestorationDataset

# ==================== 配置 ====================
ensure_output_dirs()
utils.datasets.DATA_ROOT = DISTORTED_ROOT
utils.datasets.LABEL_ROOT = LABEL_ROOT

MODEL_SAVE_DIR = CHECKPOINT_ROOT / "pdla"

NUM_CLASSES = 4          # 块级失真等级 1~4，等级越大失真越重
FEAT_SIZE = 8            # 256 / 32 = 8
IMG_SIZE = 256
BATCH_SIZE = 16
EPOCHS = 40
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
NUM_WORKERS = 8
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])
val_test_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


class DenseNetBlockClassifier(nn.Module):
    """DenseNet-121 骨干 + 1x1 卷积块级分类头（输出 8x8x4）"""

    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        backbone = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1)
        self.features = backbone.features        # 256x256 输入 -> (1024, 8, 8)
        self.head = nn.Conv2d(1024, num_classes, 1)

    def forward(self, x):
        feat = self.features(x)
        return self.head(feat)                   # (B, num_classes, 8, 8)


class PDLAWrapper(nn.Module):
    """把 PDLA 包一层 ImageNet 归一化后再喂给 DenseNetBlockClassifier。

    训练该分类器时，输入是 Normalize(mean=[0.485,0.456,0.406],
    std=[0.229,0.224,0.225]) 之后的张量；而复原网络的数据管线只做
    Resize + ToTensor（值域 [0,1]）。若推理时直接把 [0,1] 图像丢给
    pdla(x)，输入分布与训练不一致，块级等级会系统性偏移（实测偏浅），
    导致自适应退出过早、复原质量变差。推理请注入本包装器。
    """
    MEAN = [0.485, 0.456, 0.406]
    STD = [0.229, 0.224, 0.225]

    def __init__(self, net):
        super().__init__()
        self.net = net
        self.register_buffer("mean", torch.tensor(self.MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(self.STD).view(1, 3, 1, 1))

    def forward(self, x):
        return self.net((x - self.mean) / self.std)


def run_epoch(model, loader, criterion, optimizer=None, train=True):
    if train:
        model.train()
    else:
        model.eval()
    total_loss, correct, total = 0.0, 0, 0
    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for dist, _clean, _level_idx, patch_labels in tqdm(loader, leave=False):
            dist = dist.to(DEVICE, non_blocking=True)
            patch_labels = (patch_labels.to(DEVICE) - 1).long()      # 1~4 -> 0~3
            if patch_labels.shape[1:] != (FEAT_SIZE, FEAT_SIZE):
                patch_labels = nn.functional.interpolate(
                    patch_labels.float().unsqueeze(1), size=(FEAT_SIZE, FEAT_SIZE),
                    mode="nearest").squeeze(1).long()
            logits = model(dist)
            loss = criterion(logits, patch_labels)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * dist.size(0)
            correct += (logits.argmax(dim=1) == patch_labels).sum().item()
            total += patch_labels.numel()
    return total_loss / max(len(loader.dataset), 1), correct / max(total, 1)


def main():
    parser = argparse.ArgumentParser(description="训练DenseNet块级失真分类器（4级）")
    parser.add_argument("--task", default="overexposure", choices=["blur", "overexposure"])
    parser.add_argument("--level", type=int, default=3, choices=[2, 3, 4, 5])
    args = parser.parse_args()

    print(f"\n===== DenseNet块级失真分类器 : {args.task} level_{args.level} =====")
    print(f"块级等级数: {NUM_CLASSES}（1最轻 ~ {NUM_CLASSES}最重）")

    distorted_dir = DISTORTED_ROOT / args.task
    train_pairs, val_pairs, _ = build_pairs_by_level(
        distorted_dir, CLEAN_ROOT, DISTORTED_ROOT, args.level)

    train_dataset = RestorationDataset(train_pairs, transform=train_transform,
                                       task=args.task, split="train", return_patch_labels=True)
    val_dataset = RestorationDataset(val_pairs, transform=val_test_transform,
                                     task=args.task, split="val", return_patch_labels=True)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=NUM_WORKERS, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False,
                            num_workers=NUM_WORKERS, pin_memory=True)

    model = DenseNetBlockClassifier(NUM_CLASSES).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    save_dir = MODEL_SAVE_DIR / args.task / f"level_{args.level}"
    save_dir.mkdir(parents=True, exist_ok=True)
    best_path = save_dir / "block_classifier_densenet.pth"
    best_acc = 0.0

    for epoch in range(1, EPOCHS + 1):
        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer, train=True)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, train=False)
        scheduler.step()
        print(f"Epoch {epoch:3d}: Train Loss={train_loss:.4f} Acc={train_acc:.4f} | "
              f"Val Loss={val_loss:.4f} Acc={val_acc:.4f}")
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), best_path)
            print(f"  保存最佳模型，Val Acc={best_acc:.4f}")

    print(f"\n完成，最佳块级分类准确率: {best_acc:.4f}")
    print(f"模型保存至: {best_path}")


if __name__ == "__main__":
    main()
