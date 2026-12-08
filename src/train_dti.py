import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, models
from pathlib import Path
from sklearn.metrics import accuracy_score, recall_score, precision_score, f1_score
from tqdm import tqdm
import numpy as np
from PIL import Image
import random
from collections import defaultdict
import argparse

from config import CHECKPOINT_ROOT, DISTORTED_ROOT, ensure_output_dirs

# ==================== 配置参数 ====================
DATA_ROOT = DISTORTED_ROOT
MODEL_SAVE_DIR = CHECKPOINT_ROOT / "dti"
ensure_output_dirs()
MODEL_SAVE_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 32
EPOCHS = 50
LEARNING_RATE = 1e-4
NUM_WORKERS = 4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 数据集划分比例
TRAIN_RATIO = 0.6
VAL_RATIO = 0.2
TEST_RATIO = 0.2

# 固定随机种子
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

set_seed(42)

# ==================== 数据集类 ====================
class DistortionDataset(Dataset):
    def __init__(self, file_list, label_list, transform=None):
        self.file_list = file_list
        self.label_list = label_list
        self.transform = transform

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        img_path = self.file_list[idx]
        label = self.label_list[idx]
        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        return image, label

# ==================== 数据加载（按原始图像源划分）====================
def get_data_loaders():
    """
    关键修改：按原始图像源划分数据集
    同一张原始菊花图像生成的所有失真变体（各种等级、模糊/过亮）必须进入同一个集合。
    实现方式：提取每个失真图像的“原始标识”（类别名/原始文件名），按标识分组，再划分组。
    """
    blur_dir = DATA_ROOT / "blur"
    over_dir = DATA_ROOT / "overexposure"

    # 收集所有图像路径
    blur_images = list(blur_dir.rglob("*.jpg")) + list(blur_dir.rglob("*.png")) + \
                  list(blur_dir.rglob("*.jpeg")) + list(blur_dir.rglob("*.bmp"))
    over_images = list(over_dir.rglob("*.jpg")) + list(over_dir.rglob("*.png")) + \
                  list(over_dir.rglob("*.jpeg")) + list(over_dir.rglob("*.bmp"))

    print(f"找到模糊图像: {len(blur_images)} 张，过亮图像: {len(over_images)} 张")

    # 提取原始标识：相对于 DATA_ROOT 的路径中，去掉前两级目录（blur/overexposure 和 level_X），剩下的 "类别名/文件名"
    def get_origin_key(path):
        rel_path = path.relative_to(DATA_ROOT)
        parts = rel_path.parts
        # 例如: ('blur', 'level_2', '类别名', '文件名.jpg') -> '类别名/文件名'
        return f"{parts[2]}/{parts[3]}"

    # 构建标识到图像路径列表的映射
    origin_to_blur = defaultdict(list)
    for p in blur_images:
        key = get_origin_key(p)
        origin_to_blur[key].append(p)
    origin_to_over = defaultdict(list)
    for p in over_images:
        key = get_origin_key(p)
        origin_to_over[key].append(p)

    # 所有原始标识
    all_origin_keys = list(set(origin_to_blur.keys()) | set(origin_to_over.keys()))
    random.shuffle(all_origin_keys)

    # 按标识划分
    n_total = len(all_origin_keys)
    n_train = int(n_total * TRAIN_RATIO)
    n_val = int(n_total * VAL_RATIO)
    n_test = n_total - n_train - n_val

    train_keys = all_origin_keys[:n_train]
    val_keys = all_origin_keys[n_train:n_train+n_val]
    test_keys = all_origin_keys[n_train+n_val:]

    print(f"原始图像源数量: 总数={n_total}, 训练={n_train}, 验证={n_val}, 测试={n_test}")

    # 根据标识收集最终的图像路径和标签
    train_images, train_labels = [], []
    val_images, val_labels = [], []
    test_images, test_labels = [], []

    for key in train_keys:
        for img in origin_to_blur.get(key, []):
            train_images.append(img); train_labels.append(0)
        for img in origin_to_over.get(key, []):
            train_images.append(img); train_labels.append(1)
    for key in val_keys:
        for img in origin_to_blur.get(key, []):
            val_images.append(img); val_labels.append(0)
        for img in origin_to_over.get(key, []):
            val_images.append(img); val_labels.append(1)
    for key in test_keys:
        for img in origin_to_blur.get(key, []):
            test_images.append(img); test_labels.append(0)
        for img in origin_to_over.get(key, []):
            test_images.append(img); test_labels.append(1)

    print(f"最终失真图像数量: 训练={len(train_images)}, 验证={len(val_images)}, 测试={len(test_images)}")
    if not train_images or not val_images:
        raise FileNotFoundError(
            f"No distorted images found under {DATA_ROOT}. "
            "Generate the dataset or pass --data-root."
        )

    # 数据增强（训练集使用增强，验证/测试集仅用基础变换）
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    val_test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    train_dataset = DistortionDataset(train_images, train_labels, train_transform)
    val_dataset = DistortionDataset(val_images, val_labels, val_test_transform)
    test_dataset = DistortionDataset(test_images, test_labels, val_test_transform)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

    return train_loader, val_loader, test_loader

# ==================== 模型定义 ====================
def get_densenet_model(num_classes=2):
    model = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1)
    in_features = model.classifier.in_features
    model.classifier = nn.Linear(in_features, num_classes)
    return model

# ==================== 训练与评估函数 ====================
def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    all_preds, all_labels = [], []
    for images, labels in tqdm(loader, desc="Training"):
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * images.size(0)
        _, preds = torch.max(outputs, 1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
    epoch_loss = running_loss / len(loader.dataset)
    epoch_acc = accuracy_score(all_labels, all_preds)
    return epoch_loss, epoch_acc

def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in tqdm(loader, desc="Evaluating"):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            running_loss += loss.item() * images.size(0)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    epoch_loss = running_loss / len(loader.dataset)
    epoch_acc = accuracy_score(all_labels, all_preds)
    return epoch_loss, epoch_acc, all_preds, all_labels

# ==================== 主函数 ====================
def main():
    global DATA_ROOT, MODEL_SAVE_DIR, EPOCHS

    parser = argparse.ArgumentParser(description="Train the distortion-type identifier (DTI).")
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--checkpoint-root", type=Path, default=MODEL_SAVE_DIR)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    args = parser.parse_args()

    DATA_ROOT = args.data_root
    MODEL_SAVE_DIR = args.checkpoint_root
    EPOCHS = args.epochs
    MODEL_SAVE_DIR.mkdir(parents=True, exist_ok=True)

    print(f"使用设备: {DEVICE}")
    train_loader, val_loader, test_loader = get_data_loaders()

    model = get_densenet_model(num_classes=2).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    best_val_acc = 0.0
    best_model_path = MODEL_SAVE_DIR / "distortion_classifier_best.pth"

    for epoch in range(EPOCHS):
        print(f"\nEpoch {epoch+1}/{EPOCHS}")
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, DEVICE)
        val_loss, val_acc, _, _ = evaluate(model, val_loader, criterion, DEVICE)
        scheduler.step()

        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
        print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), best_model_path)
            print(f"保存最佳模型，验证准确率: {best_val_acc:.4f}")

    # 测试集评估
    print("\n===== 测试集评估 =====")
    model.load_state_dict(torch.load(best_model_path))
    test_loss, test_acc, test_preds, test_labels = evaluate(model, test_loader, criterion, DEVICE)

    recall = recall_score(test_labels, test_preds, average='macro')
    precision = precision_score(test_labels, test_preds, average='macro')
    f1 = f1_score(test_labels, test_preds, average='macro')

    print(f"测试集结果:")
    print(f"  Accuracy: {test_acc:.4f}")
    print(f"  Recall (macro): {recall:.4f}")
    print(f"  Precision (macro): {precision:.4f}")
    print(f"  F1 (macro): {f1:.4f}")

    # 保存结果
    with open(MODEL_SAVE_DIR / "distortion_classifier_results.txt", "w") as f:
        f.write(f"Accuracy: {test_acc:.4f}\n")
        f.write(f"Recall: {recall:.4f}\n")
        f.write(f"Precision: {precision:.4f}\n")
        f.write(f"F1: {f1:.4f}\n")

    print(f"\n模型已保存至: {best_model_path}")
    print("注意：表5.1中对比模型的性能请直接引用论文数值。")

if __name__ == "__main__":
    main()
