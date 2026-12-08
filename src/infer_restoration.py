"""
批量生成复原图像 - HybridAdaptiveNet (FEM + 自适应退出)
输入: data/distorted/{TASK}/level_{LEVEL}/
输出: outputs/restored/{TASK}/level_{LEVEL}/
保持原始分辨率
"""

import sys
from pathlib import Path

# ========== 先覆盖 DATA_ROOT（必须在导入 datasets 之前） ==========
import utils.datasets

import argparse
from config import DISTORTED_ROOT, RESTORED_ROOT, WEIGHTS_ROOT

_ap = argparse.ArgumentParser(description="批量生成复原图（4 级版本）")
_ap.add_argument("--task", default="blur", choices=["blur", "overexposure"])
_ap.add_argument("--level", type=int, default=2, choices=[2, 3, 4, 5])
_ap.add_argument("--distorted-root", type=Path, default=DISTORTED_ROOT)
_ap.add_argument("--weights-root", type=Path, default=WEIGHTS_ROOT)
_ap.add_argument("--output-root", type=Path, default=RESTORED_ROOT)
_args = _ap.parse_args()
TASK = _args.task
LEVEL = _args.level

DATA_ROOT = _args.distorted_root
utils.datasets.DATA_ROOT = DATA_ROOT

import torch
from torchvision import transforms
from PIL import Image
import numpy as np
from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore")

# 导入训练脚本中的模型类
from train_restoration import HybridAdaptiveNet

# ==================== 配置 ====================
INPUT_ROOT = DATA_ROOT / TASK / f"level_{LEVEL}"
OUTPUT_ROOT = _args.output_root / TASK / f"level_{LEVEL}"

MODEL_PATH = _args.weights_root / "restoration" / TASK / f"level_{LEVEL}" / "restoration_unet.pth"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_IMG_SIZE = 256

# 推理模式: True=全深度, False=自适应退出
FORCE_FULL_DEPTH = False

# 预处理：与训练时一致
transform = transforms.Compose([
    transforms.Resize((MODEL_IMG_SIZE, MODEL_IMG_SIZE)),
    transforms.ToTensor(),
])


# ==================== 加载模型 ====================
def load_model():
    if not MODEL_PATH.exists():
        print(f"错误：模型文件不存在 {MODEL_PATH}")
        return None

    model = HybridAdaptiveNet(num_classes=4, cond_dim=32).to(DEVICE)
    ckpt = torch.load(MODEL_PATH, map_location=DEVICE)
    state_dict = ckpt['model'] if isinstance(ckpt, dict) and 'model' in ckpt else ckpt
    model.load_state_dict(state_dict)
    model.eval()
    print(f"模型加载成功: {MODEL_PATH}")
    print(f"参数量: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

    # 注入块级失真程度评估模块（DenseNet PDLA）：自适应/早退推理需要它给出 8×8 块级等级
    from train_pdla import DenseNetBlockClassifier, PDLAWrapper
    pdla_path = _args.weights_root / "pdla" / TASK / f"level_{LEVEL}" / "block_classifier_densenet.pth"
    if pdla_path.exists():
        pdla = DenseNetBlockClassifier(num_classes=4).to(DEVICE)
        pdla.load_state_dict(torch.load(pdla_path, map_location=DEVICE))
        pdla.eval()
        # PDLA 训练时输入做过 ImageNet 归一化，推理时必须补上，
        # 否则块级等级预测会系统性偏移（见 train_pdla.PDLAWrapper）。
        model.pdla = PDLAWrapper(pdla).to(DEVICE).eval()
        print(f"PDLA 已加载: {pdla_path}")
    else:
        print(f"警告：未找到 PDLA 权重 {pdla_path}")
    return model


# ==================== 单张图像复原 ====================
def restore_single_image(model, img_pil):
    """
    对单张 PIL 图像进行复原
    输入缩放到 256x256 推理，输出再缩回原始分辨率
    """
    orig_w, orig_h = img_pil.size

    # 缩放到模型输入尺寸
    img_resized = img_pil.resize((MODEL_IMG_SIZE, MODEL_IMG_SIZE), Image.LANCZOS)
    img_tensor = transform(img_resized).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        # 使用自适应退出推理（与验证时一致）
        _, _, restored_tensor = model(
            img_tensor,
            force_full_depth=FORCE_FULL_DEPTH,
            target_levels=None,
            use_gt_for_exit=False
        )

    # 转回 PIL，再缩回原始分辨率
    restored_np = restored_tensor.squeeze(0).cpu().numpy().transpose(1, 2, 0)
    restored_np = np.clip(restored_np, 0, 1)
    restored_pil = Image.fromarray((restored_np * 255).astype(np.uint8))
    restored_pil = restored_pil.resize((orig_w, orig_h), Image.LANCZOS)
    return restored_pil


# ==================== 主流程 ====================
def main():
    print("=" * 60)
    print(f"复原图像生成 - {TASK} level_{LEVEL}")
    print(f"输入目录: {INPUT_ROOT}")
    print(f"输出目录: {OUTPUT_ROOT}")
    print(f"模型: {MODEL_PATH}")
    print(f"推理模式: {'全深度' if FORCE_FULL_DEPTH else '自适应退出'}")
    print(f"设备: {DEVICE}")
    print("=" * 60)

    # 检查输入目录
    if not INPUT_ROOT.exists():
        print(f"错误：输入目录不存在 {INPUT_ROOT}")
        return

    # 加载模型
    model = load_model()
    if model is None:
        return

    # 遍历所有类别子目录
    class_dirs = [d for d in INPUT_ROOT.iterdir() if d.is_dir()]
    if len(class_dirs) == 0:
        print(f"警告：{INPUT_ROOT} 下没有类别子目录")
        return

    total_images = 0
    for class_dir in sorted(class_dirs):
        class_name = class_dir.name
        out_class_dir = OUTPUT_ROOT / class_name
        out_class_dir.mkdir(parents=True, exist_ok=True)

        img_files = (list(class_dir.glob("*.jpg")) +
                     list(class_dir.glob("*.png")) +
                     list(class_dir.glob("*.jpeg")))
        if not img_files:
            continue

        for img_path in tqdm(img_files, desc=f"{class_name}"):
            img_pil = Image.open(img_path).convert('RGB')
            restored_pil = restore_single_image(model, img_pil)

            out_path = out_class_dir / img_path.name
            if img_path.suffix.lower() == '.png':
                restored_pil.save(out_path)
            else:
                restored_pil.save(out_path, quality=100)
            total_images += 1

    print(f"\n生成完成！共处理 {total_images} 张图像")
    print(f"输出目录: {OUTPUT_ROOT}")


if __name__ == "__main__":
    main()
