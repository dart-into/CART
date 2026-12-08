"""
终极版 Swin-Tiny 训练（100 epoch 优化）
- CutMix/MixUp 混合增强
- SWA 提前启动（第35 epoch）
- 余弦退火周期缩短（T_max=50）
- 高正则化（Dropout 0.5，WD 1e-3）
"""

import os
import argparse
import pickle
import shutil
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as transforms
from torchvision.transforms import RandAugment, RandomErasing
from PIL import Image
import pandas as pd
from pathlib import Path
import timm
import numpy as np
from timm.data.mixup import Mixup
from torch.optim.swa_utils import AveragedModel, SWALR
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR

from config import CHECKPOINT_ROOT, CSV_ROOT, ensure_output_dirs

# ==================== 配置 ====================
TRAIN_CSV = CSV_ROOT / "train_clear_back.csv"
VAL_CSV = CSV_ROOT / "val_clear_back.csv"
MODEL_SAVE_DIR = CHECKPOINT_ROOT / "origin_classifier"
LABEL_DATA_DIR = CSV_ROOT / "label_data"
NUM_CLASSES = 19
BATCH_SIZE = 16          # 必须为偶数
EPOCHS = 100             # 调整为 100
LR = 1e-4
WEIGHT_DECAY = 1e-3
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMG_SIZE = 224
MODEL_NAME = 'swin_tiny_patch4_window7_224'

# ======== 关键调整 ========
SWA_START = 35           # 从第35 epoch开始平均（原100）
SWA_LR = 1e-5            # SWA 固定学习率

# ==================== 数据增强（不变） ====================
train_transform = transforms.Compose([
    transforms.RandomResizedCrop(IMG_SIZE, scale=(0.7, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
    RandAugment(num_ops=2, magnitude=9),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    RandomErasing(p=0.2)
])

val_test_transform = transforms.Compose([
    transforms.Resize(int(IMG_SIZE * 1.14)),
    transforms.CenterCrop(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# ==================== 数据集 ====================
class CustomDataset(Dataset):
    def __init__(self, csv_path, transform=None, label_to_idx=None):
        self.data = pd.read_csv(csv_path, encoding='utf-8')
        self.transform = transform
        if label_to_idx is None:
            unique_labels = self.data['label'].unique()
            self.label_to_idx = {label: idx for idx, label in enumerate(unique_labels)}
        else:
            self.label_to_idx = label_to_idx

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        img_path = row['image_path']
        label_str = row['label']
        label = self.label_to_idx[label_str]
        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        return image, label

# ==================== 模型 ====================
class SwinTinyClassifier(nn.Module):
    def __init__(self, num_classes, model_name='swin_tiny_patch4_window7_224', pretrained=True):
        super().__init__()
        self.backbone = timm.create_model(model_name, pretrained=pretrained, num_classes=0)
        self.num_features = self.backbone.num_features
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(self.num_features, num_classes)
        )

    def forward(self, x):
        features = self.backbone(x)
        return self.classifier(features)

# ==================== 主训练 ====================
def main():
    global EPOCHS

    parser = argparse.ArgumentParser(description="Train the Swin-Tiny origin classifier.")
    parser.add_argument("--train-csv", type=Path, default=TRAIN_CSV)
    parser.add_argument("--val-csv", type=Path, default=VAL_CSV)
    parser.add_argument("--checkpoint-root", type=Path, default=MODEL_SAVE_DIR)
    parser.add_argument("--label-data-root", type=Path, default=LABEL_DATA_DIR)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    args = parser.parse_args()

    EPOCHS = args.epochs
    ensure_output_dirs()
    args.checkpoint_root.mkdir(parents=True, exist_ok=True)
    args.label_data_root.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(args.train_csv, encoding='utf-8')
    unique_labels = train_df['label'].unique()
    label_to_idx = {label: idx for idx, label in enumerate(unique_labels)}
    with open(args.label_data_root / "label_to_idx.pkl", 'wb') as f:
        pickle.dump(label_to_idx, f)

    train_dataset = CustomDataset(args.train_csv, transform=train_transform, label_to_idx=label_to_idx)
    val_dataset = CustomDataset(args.val_csv, transform=val_test_transform, label_to_idx=label_to_idx)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=4, pin_memory=True, prefetch_factor=2,
                              drop_last=True)   # 确保偶数
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False,
                            num_workers=4, pin_memory=True)

    model = SwinTinyClassifier(NUM_CLASSES, model_name=MODEL_NAME, pretrained=True).to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    # ======== 学习率调度：warmup 5 epoch + 余弦退火周期 50 ========
    warmup_epochs = 5
    warmup_scheduler = LinearLR(optimizer, start_factor=0.1, total_iters=warmup_epochs)
    main_scheduler = CosineAnnealingLR(optimizer, T_max=50, eta_min=1e-6)   # T_max=50

    # ======== Mixup/CutMix ========
    mixup_fn = Mixup(
        mixup_alpha=0.8, cutmix_alpha=1.0, prob=0.5, switch_prob=0.5,
        label_smoothing=0.1, num_classes=NUM_CLASSES
    )

    # ======== SWA ========
    swa_model = AveragedModel(model)
    swa_scheduler = SWALR(optimizer, swa_lr=SWA_LR)

    best_val_acc = 0.0
    trigger_times = 0
    patience = 15

    for epoch in range(1, EPOCHS + 1):
        # ---------- 训练 ----------
        model.train()
        train_loss = 0.0
        train_total = 0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
            if mixup_fn is not None:
                inputs, labels = mixup_fn(inputs, labels)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            train_loss += loss.item() * inputs.size(0)
            train_total += inputs.size(0)
        train_loss /= train_total

        # ---------- 验证 ----------
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * inputs.size(0)
                _, preds = torch.max(outputs, 1)
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)
        val_acc = val_correct / val_total
        val_loss /= val_total

        current_lr = optimizer.param_groups[0]['lr']
        print(f"Epoch {epoch}/{EPOCHS} | LR: {current_lr:.2e} | "
              f"Train Loss: {train_loss:.4f} | "
              f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")

        # ---------- 学习率调度 ----------
        if epoch <= warmup_epochs:
            warmup_scheduler.step()
        else:
            main_scheduler.step()

        # ---------- SWA 更新 ----------
        if epoch >= SWA_START:
            swa_model.update_parameters(model)
            swa_scheduler.step()

        # ---------- 保存最佳模型 ----------
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), args.checkpoint_root / "classifier_best.pth")
            print(f"  -> 新的最佳模型 (Val Acc={best_val_acc:.4f})")
            trigger_times = 0
        else:
            trigger_times += 1
            if trigger_times >= patience:
                print(f"早停于 epoch {epoch}，最佳 Val Acc = {best_val_acc:.4f}")
                break

    # 保存 SWA 模型
    torch.save(swa_model.module.state_dict(), args.checkpoint_root / "classifier_swa.pth")
    print(f"SWA 模型已保存至 {args.checkpoint_root / 'classifier_swa.pth'}")

    # 评估 SWA 模型
    swa_model.eval()
    swa_correct = 0
    swa_total = 0
    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
            outputs = swa_model(inputs)
            _, preds = torch.max(outputs, 1)
            swa_correct += (preds == labels).sum().item()
            swa_total += labels.size(0)
    swa_acc = swa_correct / swa_total
    print(f"SWA 模型验证集准确率: {swa_acc:.4f}")
    print(f"最佳原模型验证集准确率: {best_val_acc:.4f}")

    if swa_acc > best_val_acc:
        torch.save(swa_model.module.state_dict(), args.checkpoint_root / "classifier_final.pth")
        print("SWA 模型优于原最佳模型，已保存为 classifier_final.pth")
    else:
        shutil.copy(args.checkpoint_root / "classifier_best.pth",
                    args.checkpoint_root / "classifier_final.pth")
        print("原最佳模型已复制为 classifier_final.pth")

    print(f"训练完成，最佳验证准确率（原模型）: {best_val_acc:.4f}")

if __name__ == "__main__":
    main()
