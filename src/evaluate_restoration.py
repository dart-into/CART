"""
测试集评估 - HybridAdaptiveNet
计算测试集上失真图与复原图的 MSE、PSNR、SSIM
对比两种推理模式：全深度 → 自适应退出
新增：
  1. 平均每图推理时间对比
  2. 理论计算量统计（块级平均解码深度 + 计算量减少百分比）
"""

import sys
from pathlib import Path

import utils.datasets

import argparse
from config import CLEAN_ROOT, DISTORTED_ROOT, RESULT_ROOT, WEIGHTS_ROOT

_ap = argparse.ArgumentParser(description="复原网络测试（4 级版本）")
_ap.add_argument("--task", default="overexposure", choices=["blur", "overexposure"])
_ap.add_argument("--level", type=int, default=3, choices=[2, 3, 4, 5])
_ap.add_argument("--distorted-root", type=Path, default=DISTORTED_ROOT)
_ap.add_argument("--clean-root", type=Path, default=CLEAN_ROOT)
_ap.add_argument("--weights-root", type=Path, default=WEIGHTS_ROOT)
_ap.add_argument("--result-root", type=Path, default=RESULT_ROOT / "restoration")
_args = _ap.parse_args()
TASK = _args.task
LEVEL = _args.level

DATA_ROOT = _args.distorted_root
CLEAN_ROOT = _args.clean_root
utils.datasets.DATA_ROOT = DATA_ROOT

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms
import numpy as np
from tqdm import tqdm
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
import csv
import time

from train_restoration import HybridAdaptiveNet
from utils.datasets import RestorationDataset
from utils.data_utils import build_pairs_by_level

# ==================== 配置 ====================
MODEL_PATH = _args.weights_root / "restoration" / TASK / f"level_{LEVEL}" / "restoration_unet.pth"

BATCH_SIZE = 8
NUM_WORKERS = 4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMG_SIZE = 256

OUTPUT_DIR = _args.result_root
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

val_test_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
])


# ==================== 指标计算 ====================
def compute_metrics(pred_np, target_np):
    pred_np = np.clip(pred_np, 0, 1)
    target_np = np.clip(target_np, 0, 1)
    pred_255 = pred_np * 255.0
    target_255 = target_np * 255.0
    mse = np.mean((pred_255 - target_255) ** 2)
    pred_uint8 = pred_255.astype(np.uint8)
    target_uint8 = target_255.astype(np.uint8)
    psnr = peak_signal_noise_ratio(target_uint8, pred_uint8, data_range=255)
    ssim = structural_similarity(target_uint8, pred_uint8, channel_axis=2, data_range=255)
    return mse, psnr, ssim


# ==================== 评估函数（加时间统计） ====================
def evaluate(model, loader, device, force_full_depth=False):
    model.eval()

    dist_mse_list, dist_psnr_list, dist_ssim_list = [], [], []
    rec_mse_list, rec_psnr_list, rec_ssim_list = [], [], []
    per_sample = []
    total_infer_time = 0.0
    total_images = 0

    with torch.no_grad():
        for batch in tqdm(loader, desc=f"评估 (force_full_depth={force_full_depth})"):
            dist = batch[0].to(device)
            clean = batch[1].to(device)
            img_paths = batch[2] if len(batch) > 2 else None

            if device.type == 'cuda':
                torch.cuda.synchronize()
            t0 = time.time()

            _, _, final = model(dist, force_full_depth=force_full_depth,
                                 target_levels=None, use_gt_for_exit=False)

            if device.type == 'cuda':
                torch.cuda.synchronize()
            t1 = time.time()

            total_infer_time += (t1 - t0)
            total_images += dist.size(0)

            if final is None:
                continue

            for i in range(dist.size(0)):
                dist_np = dist[i].cpu().numpy().transpose(1, 2, 0)
                clean_np = clean[i].cpu().numpy().transpose(1, 2, 0)
                rec_np = final[i].cpu().numpy().transpose(1, 2, 0)

                mse_d, psnr_d, ssim_d = compute_metrics(dist_np, clean_np)
                dist_mse_list.append(mse_d)
                dist_psnr_list.append(psnr_d)
                dist_ssim_list.append(ssim_d)

                mse_r, psnr_r, ssim_r = compute_metrics(rec_np, clean_np)
                rec_mse_list.append(mse_r)
                rec_psnr_list.append(psnr_r)
                rec_ssim_list.append(ssim_r)

                per_sample.append({
                    'image_path': img_paths[i] if img_paths is not None else f"sample_{i}",
                    'dist_mse': mse_d, 'dist_psnr': psnr_d, 'dist_ssim': ssim_d,
                    'rec_mse': mse_r, 'rec_psnr': psnr_r, 'rec_ssim': ssim_r,
                    'ssim_gain': ssim_r - ssim_d,
                })

    dist_avg = (np.mean(dist_mse_list), np.mean(dist_psnr_list), np.mean(dist_ssim_list))
    rec_avg = (np.mean(rec_mse_list), np.mean(rec_psnr_list), np.mean(rec_ssim_list))
    avg_time_per_image = total_infer_time / total_images * 1000

    return dist_avg, rec_avg, per_sample, avg_time_per_image


# ==================== 新增：理论计算量统计 ====================
@torch.no_grad()
def evaluate_theoretical(model, loader, device):
    """
    只统计理论计算量，不测墙钟时间。
    返回：
        avg_depth: 块级平均解码深度
        depth_dist: 各深度的块数分布
        reduction: 理论计算量减少百分比
        total_blocks: 总块数
    """
    model.eval()

    total_blocks_depth = 0.0    # 累加每个块的退出深度
    total_blocks = 0            # 累加块的总数
    depth_dist = {1: 0, 2: 0, 3: 0, 4: 0}

    for batch in tqdm(loader, desc="统计理论计算量"):
        dist = batch[0].to(device)

        # 块级等级由 DenseNet PDLA 预测（model.pdla 已在 main() 中注入）
        levels = model._resolve_levels(dist, None)            # (B, 8, 8)，0~3 类索引
        depths = model.exit_depth[levels]                     # (B, 8, 8)

        total_blocks_depth += depths.float().sum().item()
        total_blocks += depths.numel()
        for d in [1, 2, 3, 4]:
            depth_dist[d] += int((depths == d).sum().item())

    avg_depth = total_blocks_depth / total_blocks if total_blocks > 0 else 0.0
    full_depth = 4.0
    reduction = (full_depth - avg_depth) / full_depth * 100

    return avg_depth, depth_dist, reduction, total_blocks


# ==================== 主函数 ====================
def main():
    print(f"\n{'=' * 60}")
    print(f"测试集评估 - {TASK} level_{LEVEL}")
    print(f"模型: {MODEL_PATH}")
    print(f"设备: {DEVICE}")
    print(f"{'=' * 60}")

    if not MODEL_PATH.exists():
        print(f"错误：模型文件不存在 {MODEL_PATH}")
        return

    # ---------- 构建测试集 ----------
    distorted_dir = DATA_ROOT / TASK
    _, _, test_pairs = build_pairs_by_level(distorted_dir, CLEAN_ROOT, DATA_ROOT, LEVEL)

    if len(test_pairs) == 0:
        print(f"警告：等级 {LEVEL} 测试集为空")
        return

    print(f"测试样本数: {len(test_pairs)}")

    test_dataset = RestorationDataset(test_pairs, transform=val_test_transform,
                                       task=TASK, split="test", return_patch_labels=False)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False,
                             num_workers=NUM_WORKERS, pin_memory=True)

    # ---------- 加载模型 ----------
    model = HybridAdaptiveNet(num_classes=4, cond_dim=32).to(DEVICE)
    ckpt = torch.load(MODEL_PATH, map_location=DEVICE)
    if isinstance(ckpt, dict) and 'model' in ckpt:
        model.load_state_dict(ckpt['model'])
    else:
        model.load_state_dict(ckpt)
    model.eval()
    print(f"模型加载成功，参数量: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

    # ---------- 注入块级失真程度评估模块（DenseNet PDLA）----------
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
        print(f"警告：未找到 PDLA 权重 {pdla_path}，自适应/早退模式将无法获得块级等级")

    # ===== 预热 =====
    print("\n预热中...")
    warmup_batch = next(iter(test_loader))[0].to(DEVICE)
    for _ in range(5):
        with torch.no_grad():
            model(warmup_batch, force_full_depth=True, target_levels=None, use_gt_for_exit=False)
            model(warmup_batch, force_full_depth=False, target_levels=None, use_gt_for_exit=False)
    if DEVICE.type == 'cuda':
        torch.cuda.synchronize()

    # ====================================================================
    # 模式1：全流程（全深度）—— 先测
    # ====================================================================
    print(f"\n{'=' * 60}")
    print("模式1：全流程 / 全深度 (force_full_depth=True)")
    print(f"{'=' * 60}")
    dist_avg_fl, rec_avg_fl, per_sample_fl, time_fl = evaluate(
        model, test_loader, DEVICE, force_full_depth=True
    )

    # ====================================================================
    # 模式2：逐块退出（自适应退出）—— 后测
    # ====================================================================
    print(f"\n{'=' * 60}")
    print("模式2：逐块退出 / 自适应退出 (force_full_depth=False)")
    print(f"{'=' * 60}")
    dist_avg_ad, rec_avg_ad, per_sample_ad, time_ad = evaluate(
        model, test_loader, DEVICE, force_full_depth=False
    )

    # ====================================================================
    # 新增：理论计算量统计
    # ====================================================================
    print(f"\n{'=' * 60}")
    print("理论计算量统计")
    print(f"{'=' * 60}")
    avg_depth, depth_dist, reduction, total_blocks = evaluate_theoretical(
        model, test_loader, DEVICE
    )

    print(f"\n块级深度分布（共 {total_blocks} 块）:")
    for d in [1, 2, 3, 4]:
        pct = depth_dist[d] / total_blocks * 100 if total_blocks > 0 else 0
        print(f"  深度{d}: {depth_dist[d]:>8d} 块 ({pct:>5.1f}%)")

    print(f"\n平均解码深度: {avg_depth:.4f} 层（全深度=4.0）")
    print(f"理论计算量减少: {reduction:.2f}%")

    # ====================================================================
    # 结果对比
    # ====================================================================
    print(f"\n{'=' * 80}")
    print(f"结果对比")
    print(f"{'=' * 80}")
    print(f"{'指标':<16}{'全流程(全深度)':<20}{'逐块退出(自适应)':<20}{'变化':<20}")
    print(f"{'-' * 76}")

    print(f"{'失真图 MSE':<16}{dist_avg_fl[0]:<20.4f}{dist_avg_ad[0]:<20.4f}{'—':<20}")
    print(f"{'失真图 PSNR':<16}{dist_avg_fl[1]:<20.4f}{dist_avg_ad[1]:<20.4f}{'—':<20}")
    print(f"{'失真图 SSIM':<16}{dist_avg_fl[2]:<20.4f}{dist_avg_ad[2]:<20.4f}{'—':<20}")
    print(f"{'-' * 76}")
    print(f"{'复原图 MSE':<16}{rec_avg_fl[0]:<20.4f}{rec_avg_ad[0]:<20.4f}{rec_avg_ad[0]-rec_avg_fl[0]:<+20.4f}")
    print(f"{'复原图 PSNR':<16}{rec_avg_fl[1]:<20.4f}{rec_avg_ad[1]:<20.4f}{rec_avg_ad[1]-rec_avg_fl[1]:<+20.4f}")
    print(f"{'复原图 SSIM':<16}{rec_avg_fl[2]:<20.4f}{rec_avg_ad[2]:<20.4f}{rec_avg_ad[2]-rec_avg_fl[2]:<+20.4f}")
    print(f"{'-' * 76}")
    print(f"{'平均每图推理时间':<16}{time_fl:<20.4f}{time_ad:<20.4f}{time_ad-time_fl:<+20.4f}")
    print(f"{'(ms)':<16}{'(全流程)':<20}{'(逐块退出)':<20}{'(差值)':<20}")
    print(f"{'=' * 80}")

    # 加速比
    if time_fl > 0:
        speedup = (time_fl - time_ad) / time_fl * 100
        print(f"\n墙钟时间加速比: {speedup:+.2f}%")
        if speedup > 0:
            print(f"逐块退出比全流程快 {speedup:.2f}%")
        else:
            print(f"逐块退出比全流程慢 {-speedup:.2f}%")

    print(f"\n理论计算量减少: {reduction:.2f}%")
    print(f"平均解码深度: {avg_depth:.4f} 层 (全深度=4.0)")

    # ====================================================================
    # 保存结果
    # ====================================================================
    # 保存全深度的汇总
    summary_fl_path = OUTPUT_DIR / f"summary_{TASK}_level_{LEVEL}_full.csv"
    with open(summary_fl_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['metric', 'distorted', 'restored', 'gain', 'avg_time_ms'])
        writer.writerow(['MSE', f"{dist_avg_fl[0]:.6f}", f"{rec_avg_fl[0]:.6f}",
                         f"{rec_avg_fl[0] - dist_avg_fl[0]:+.6f}", f"{time_fl:.4f}"])
        writer.writerow(['PSNR', f"{dist_avg_fl[1]:.4f}", f"{rec_avg_fl[1]:.4f}",
                         f"{rec_avg_fl[1] - dist_avg_fl[1]:+.4f}", f"{time_fl:.4f}"])
        writer.writerow(['SSIM', f"{dist_avg_fl[2]:.4f}", f"{rec_avg_fl[2]:.4f}",
                         f"{rec_avg_fl[2] - dist_avg_fl[2]:+.4f}", f"{time_fl:.4f}"])
    print(f"\n全流程汇总已保存: {summary_fl_path}")

    # 保存自适应退出的汇总
    summary_ad_path = OUTPUT_DIR / f"summary_{TASK}_level_{LEVEL}_adaptive.csv"
    with open(summary_ad_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['metric', 'distorted', 'restored', 'gain', 'avg_time_ms'])
        writer.writerow(['MSE', f"{dist_avg_ad[0]:.6f}", f"{rec_avg_ad[0]:.6f}",
                         f"{rec_avg_ad[0] - dist_avg_ad[0]:+.6f}", f"{time_ad:.4f}"])
        writer.writerow(['PSNR', f"{dist_avg_ad[1]:.4f}", f"{rec_avg_ad[1]:.4f}",
                         f"{rec_avg_ad[1] - dist_avg_ad[1]:+.4f}", f"{time_ad:.4f}"])
        writer.writerow(['SSIM', f"{dist_avg_ad[2]:.4f}", f"{rec_avg_ad[2]:.4f}",
                         f"{rec_avg_ad[2] - dist_avg_ad[2]:+.4f}", f"{time_ad:.4f}"])
    print(f"逐块退出汇总已保存: {summary_ad_path}")

    # 保存对比表（含理论计算量）
    compare_path = OUTPUT_DIR / f"compare_{TASK}_level_{LEVEL}.csv"
    with open(compare_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['metric', 'full', 'adaptive', 'diff'])
        writer.writerow(['dist_mse', f"{dist_avg_fl[0]:.4f}", f"{dist_avg_ad[0]:.4f}", '—'])
        writer.writerow(['dist_psnr', f"{dist_avg_fl[1]:.4f}", f"{dist_avg_ad[1]:.4f}", '—'])
        writer.writerow(['dist_ssim', f"{dist_avg_fl[2]:.4f}", f"{dist_avg_ad[2]:.4f}", '—'])
        writer.writerow(['rec_mse', f"{rec_avg_fl[0]:.4f}", f"{rec_avg_ad[0]:.4f}",
                         f"{rec_avg_ad[0] - rec_avg_fl[0]:+.4f}"])
        writer.writerow(['rec_psnr', f"{rec_avg_fl[1]:.4f}", f"{rec_avg_ad[1]:.4f}",
                         f"{rec_avg_ad[1] - rec_avg_fl[1]:+.4f}"])
        writer.writerow(['rec_ssim', f"{rec_avg_fl[2]:.4f}", f"{rec_avg_ad[2]:.4f}",
                         f"{rec_avg_ad[2] - rec_avg_fl[2]:+.4f}"])
        writer.writerow(['wall_clock_ms', f"{time_fl:.4f}", f"{time_ad:.4f}",
                         f"{time_ad - time_fl:+.4f}"])
        writer.writerow(['avg_depth', '4.0000', f"{avg_depth:.4f}",
                         f"{avg_depth - 4.0:+.4f}"])
        writer.writerow(['compute_reduction(%)', '0.00', f"{reduction:.2f}",
                         f"{reduction:+.2f}"])
        for d in [1, 2, 3, 4]:
            writer.writerow([f'blocks_depth_{d}', '0', depth_dist[d],
                             f"{depth_dist[d]/total_blocks*100:.2f}%"])
    print(f"对比表已保存: {compare_path}")

    # 保存自适应退出的详细结果
    detail_path = OUTPUT_DIR / f"detail_{TASK}_level_{LEVEL}_adaptive.csv"
    with open(detail_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['image_path', 'dist_mse', 'dist_psnr', 'dist_ssim',
                         'rec_mse', 'rec_psnr', 'rec_ssim', 'ssim_gain'])
        for s in per_sample_ad:
            writer.writerow([
                s['image_path'],
                f"{s['dist_mse']:.6f}", f"{s['dist_psnr']:.4f}", f"{s['dist_ssim']:.4f}",
                f"{s['rec_mse']:.6f}", f"{s['rec_psnr']:.4f}", f"{s['rec_ssim']:.4f}",
                f"{s['ssim_gain']:+.4f}"
            ])
    print(f"逐块退出详细结果已保存: {detail_path}")


if __name__ == "__main__":
    main()
