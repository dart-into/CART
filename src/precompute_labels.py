"""
生成8x8块级SSIM标签（适配256分辨率，4级版本）
输出标签尺寸为 (8,8)，取值范围1~4，等级越大表示该块失真越重。

与原版的区别：原版按6个阈值把图像块划分为1~6级，再用退出深度表
[4,4,3,2,1,1]映射到4个解码深度；本版本直接划分为4级，块级等级即
解码深度，不再需要映射表。
"""

import numpy as np
from pathlib import Path
from tqdm import tqdm
from skimage.metrics import structural_similarity as ssim
from PIL import Image
import argparse

from config import CLEAN_ROOT, DISTORTED_ROOT as DATA_ROOT, LABEL_ROOT

# ==================== 配置路径 ====================
IMG_SIZE = 256
FEAT_H, FEAT_W = 8, 8   # 特征图尺寸
PATCH_SIZE = IMG_SIZE // FEAT_H  # 32

# SSIM等级阈值（4级，1最轻、4最重；0.95 与 0.70 取自块级SSIM分布的分位点）
SSIM_THRESHOLDS = [0.70, 0.85, 0.95]

def ssim_to_level(ssim_val):
    """SSIM -> 块级失真等级1~4（1最轻，4最重，等级即解码深度）"""
    if ssim_val > SSIM_THRESHOLDS[2]:
        return 1
    if ssim_val > SSIM_THRESHOLDS[1]:
        return 2
    if ssim_val > SSIM_THRESHOLDS[0]:
        return 3
    return 4

def compute_patch_labels_8x8(dist_img_path, clean_img_path):
    dist_pil = Image.open(dist_img_path).convert('RGB').resize((IMG_SIZE, IMG_SIZE))
    clean_pil = Image.open(clean_img_path).convert('RGB').resize((IMG_SIZE, IMG_SIZE))
    dist = np.array(dist_pil) / 255.0
    clean = np.array(clean_pil) / 255.0
    labels = np.zeros((FEAT_H, FEAT_W), dtype=np.int64)
    for i in range(FEAT_H):
        for j in range(FEAT_W):
            d_patch = dist[i*PATCH_SIZE:(i+1)*PATCH_SIZE, j*PATCH_SIZE:(j+1)*PATCH_SIZE, :]
            c_patch = clean[i*PATCH_SIZE:(i+1)*PATCH_SIZE, j*PATCH_SIZE:(j+1)*PATCH_SIZE, :]
            ssim_val = ssim(c_patch, d_patch, channel_axis=2, data_range=1.0)
            labels[i, j] = ssim_to_level(ssim_val)
    return labels

def process_task(task):
    dist_root = DATA_ROOT / task
    if not dist_root.exists():
        return
    for level_dir in dist_root.glob("level_*"):
        level = level_dir.name
        for class_dir in level_dir.iterdir():
            if not class_dir.is_dir():
                continue
            class_name = class_dir.name
            clean_class_dir = CLEAN_ROOT / class_name
            if not clean_class_dir.exists():
                continue
            out_dir = LABEL_ROOT / task / level / class_name
            out_dir.mkdir(parents=True, exist_ok=True)
            for img_path in tqdm(list(class_dir.glob("*.*")), desc=f"{task}/{level}/{class_name}"):
                # 对应清晰图
                clean_path = clean_class_dir / img_path.name
                if not clean_path.exists():
                    for ext in ['.jpg', '.png', '.jpeg']:
                        alt = clean_class_dir / (img_path.stem + ext)
                        if alt.exists():
                            clean_path = alt
                            break
                if not clean_path.exists():
                    continue
                labels = compute_patch_labels_8x8(img_path, clean_path)
                out_path = out_dir / (img_path.stem + ".npy")
                np.save(out_path, labels)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser = argparse.ArgumentParser(description="生成4级块级SSIM标签")
    parser.add_argument("--task", default="overexposure", choices=["blur", "overexposure", "both"],
                        help="生成哪一类失真图像的标签，默认两类都生成")
    args = parser.parse_args()
    LABEL_ROOT.mkdir(parents=True, exist_ok=True)
    tasks = ["blur", "overexposure"] if args.task == "both" else [args.task]
    for task in tasks:
        print(f"===== 生成 {task} 的块级标签 =====")
        process_task(task)
    print(f"\n标签生成完成，输出目录: {LABEL_ROOT}")
