"""
失真等级分类器训练脚本（DenseNet版）
分别训练 过曝（overexposure）和 模糊（blur）两类失真等级分类器
输入：整张图像
输出：失真等级（0=等级2, 1=等级3, 2=等级4, 3=等级5）
"""

import warnings
warnings.filterwarnings("ignore")

import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, models
from pathlib import Path
from tqdm import tqdm
from PIL import Image
import numpy as np
import random

from config import CHECKPOINT_ROOT, DISTORTED_ROOT, ensure_output_dirs

random.seed(42)
torch.manual_seed(42)


# ============================================================
# DenseNet-121 失真等级分类器
# ============================================================
def get_densenet_model(num_classes=4):
    """DenseNet-121 失真等级分类器（ImageNet预训练）"""
    model = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1)
    in_features = model.classifier.in_features
    model.classifier = nn.Linear(in_features, num_classes)
    return model


# ============================================================
# 数据集：按等级文件夹读取
# ============================================================
class DistortionLevelDataset(Dataset):
    """
    数据目录结构：
        root/
          level_2/类别/图片.jpg
          level_3/类别/图片.jpg
          level_4/类别/图片.jpg
          level_5/类别/图片.jpg
    标签映射：level_2 → 0, level_3 → 1, level_4 → 2, level_5 → 3
    """
    def __init__(self, root_dir, transform=None, split='train',
                 train_ratio=0.6, val_ratio=0.2, seed=42):
        self.root = Path(root_dir)
        self.transform = transform
        self.samples = []

        level_map = {'level_2': 0, 'level_3': 1, 'level_4': 2, 'level_5': 3}
        for level_name, label in level_map.items():
            level_dir = self.root / level_name
            if not level_dir.exists():
                continue
            for img_path in level_dir.rglob("*.jpg"):
                self.samples.append((str(img_path), label))
            for img_path in level_dir.rglob("*.png"):
                self.samples.append((str(img_path), label))

        # 按类别分层划分 train/val/test
        random.seed(seed)
        by_label = {}
        for s in self.samples:
            by_label.setdefault(s[1], []).append(s)

        train_list, val_list, test_list = [], [], []
        for label, items in by_label.items():
            random.shuffle(items)
            n = len(items)
            n_train = int(n * train_ratio)
            n_val = int(n * val_ratio)
            train_list.extend(items[:n_train])
            val_list.extend(items[n_train:n_train + n_val])
            test_list.extend(items[n_train + n_val:])

        if split == 'train':
            self.samples = train_list
        elif split == 'val':
            self.samples = val_list
        else:
            self.samples = test_list

        print(f"[{split}] 样本数: {len(self.samples)}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        img = Image.open(img_path).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, label


# ============================================================
# 训练一个失真类型的分类器
# ============================================================
def train_classifier(task, data_root, save_dir, device,
                      batch_size=32, epochs=30, lr=1e-4, img_size=224):
    """
    Args:
        task: "overexposure" 或 "blur"
        data_root: 失真图根目录，例如 data/distorted/overexposure
    """
    print(f"\n{'=' * 60}")
    print(f"训练 {task} 失真等级分类器 (DenseNet-121)")
    print(f"{'=' * 60}")

    # 预处理（与DenseNet-121的ImageNet预训练一致）
    train_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    val_test_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # 数据集
    train_set = DistortionLevelDataset(data_root, transform=train_transform, split='train')
    val_set = DistortionLevelDataset(data_root, transform=val_test_transform, split='val')
    test_set = DistortionLevelDataset(data_root, transform=val_test_transform, split='test')

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                              num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False,
                            num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False,
                             num_workers=4, pin_memory=True)

    # 模型
    model = get_densenet_model(num_classes=4).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"参数量: {total_params / 1e6:.2f}M")

    # 优化器
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()

    # 保存路径
    save_dir = Path(save_dir) / task / "level_classifier"
    save_dir.mkdir(parents=True, exist_ok=True)
    best_path = save_dir / "best_classifier.pth"

    best_val_acc = 0.0

    for epoch in range(1, epochs + 1):
        # ---- 训练 ----
        model.train()
        train_loss, train_correct, train_total = 0, 0, 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}")
        for imgs, labels in pbar:
            imgs = imgs.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            logits = model(imgs)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * imgs.size(0)
            preds = logits.argmax(dim=1)
            train_correct += (preds == labels).sum().item()
            train_total += labels.size(0)
            pbar.set_postfix(loss=loss.item(), acc=train_correct / train_total)

        train_acc = train_correct / train_total

        # ---- 验证 ----
        model.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs = imgs.to(device)
                labels = labels.to(device)
                logits = model(imgs)
                preds = logits.argmax(dim=1)
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)
        val_acc = val_correct / val_total

        scheduler.step()
        print(f"Epoch {epoch}: Train Acc={train_acc:.4f}, Val Acc={val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), best_path)
            print(f"  ✅ 保存最佳模型 (Val Acc={best_val_acc:.4f})")

    # ---- 测试 ----
    print(f"\n加载最佳模型进行测试...")
    model.load_state_dict(torch.load(best_path, map_location=device))
    model.eval()
    test_correct, test_total = 0, 0
    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs = imgs.to(device)
            labels = labels.to(device)
            logits = model(imgs)
            preds = logits.argmax(dim=1)
            test_correct += (preds == labels).sum().item()
            test_total += labels.size(0)
    test_acc = test_correct / test_total
    print(f"\n【{task}】最终测试准确率: {test_acc:.4f}")
    print(f"模型保存至: {best_path}")

    return test_acc


# ============================================================
# 主程序
# ============================================================
def main():
    parser = argparse.ArgumentParser(description="Train image-level distortion-level assessors (IDLA).")
    parser.add_argument("--tasks", nargs="+", default=["blur", "overexposure"],
                        choices=["blur", "overexposure"])
    parser.add_argument("--data-root", type=Path, default=DISTORTED_ROOT)
    parser.add_argument("--checkpoint-root", type=Path, default=CHECKPOINT_ROOT / "idla")
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args()

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {DEVICE}")

    ensure_output_dirs()
    DATA_ROOT = args.data_root
    SAVE_DIR = args.checkpoint_root

    results = {}

    for task in args.tasks:
        task_root = DATA_ROOT / task
        if task_root.exists():
            results[task] = train_classifier(
                task=task,
                data_root=task_root,
                save_dir=SAVE_DIR,
                device=DEVICE,
                batch_size=32,
                epochs=args.epochs,
                lr=1e-4,
            )
        else:
            print(f"{task} distorted-image directory not found; skipped")

    # ---- 汇总 ----
    print(f"\n{'=' * 60}")
    print("训练完成汇总")
    print(f"{'=' * 60}")
    for task, acc in results.items():
        print(f"{task:<20} 测试准确率: {acc:.4f}")


if __name__ == "__main__":
    main()
