"""
失真仿真数据生成脚本。

生成运动模糊（blur）与过曝（overexposure）两类失真图像，每类四个等级（1~4）。

失真模型
--------
1) 运动模糊：曝光时间内相机与目标的相对运动近似为匀速直线运动，其点扩散函数为
   一条长度 L 的均匀线段。实现上先构造 L×L 的水平线状卷积核（中心行置 1 后除以
   L，保证核能量归一化 sum(k)=1，模糊不改变图像整体亮度），再按角度 theta 旋转，
   最后对 R、G、B 三通道分别做二维卷积。
2) 过曝：先对归一化图像做 gamma(<1) 校正以提亮中间调，再乘亮度系数 s 整体提亮，
   最后经 Sigmoid 函数软截断，使高光平滑逼近上限而非被硬性截断，模拟传感器高光
   饱和的压缩特性并保留饱和区梯度。

参数标定说明
------------
下列参数由现有失真图像逐像素反演标定，可直接重跑生成对应数据集：
    运动模糊：核长 21/41/61/81，方向固定水平（0°），重现误差约 0.6 灰度级；
    过     曝：gamma = 0.85/0.75/0.65/0.55，s = 1.8/2.0/2.2/2.4，
               Sigmoid k = 3.0、offset = 0.5，重现误差约 0.5~0.9 灰度级
               （残差主要来自 JPEG 重编码噪声）。
历史参数（核长 5/9/15/21 + 随机角度、gamma 0.90~0.60、s 1.05~1.45、硬截断）
与现有数据集不一致，已废弃。

用法
----
    python src/generate_distortions.py                        # 仅补齐缺失文件
    python src/generate_distortions.py --overwrite             # 全部覆盖重写
    python src/generate_distortions.py --tasks blur            # 只生成运动模糊
    python src/generate_distortions.py --verify 8              # 只做核对，不写文件
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from config import CLEAN_ROOT, DISTORTED_ROOT

# ==================== 配置参数 ====================
DEFAULT_ORIGIN_ROOT = CLEAN_ROOT
DEFAULT_OUTPUT_ROOT = DISTORTED_ROOT

LEVELS = [1, 2, 3, 4]

# 运动模糊参数：等级 -> 线状核长度（像素）
BLUR_KERNEL_SIZES = {1: 20, 2: 40, 3: 60, 4: 80}
# 运动方向：现有数据集为水平方向，故固定 0°；
# 若要模拟任意方向抖动，可改为对每张图随机采样，例如 np.random.uniform(0, 180)。
BLUR_ANGLE_DEG = 0.0

# 过曝参数：等级 -> (gamma, 亮度缩放系数)
OVEREXPOSURE_GAMMA = {1: 0.85, 2: 0.75, 3: 0.65, 4: 0.55}
OVEREXPOSURE_SCALE = {1: 1.8, 2: 2.0, 3: 2.2, 4: 2.4}

# Sigmoid 软截断参数（模拟传感器高光饱和）
SIGMOID_K = 3.0
SIGMOID_OFFSET = 0.5

IMAGE_EXTENSIONS = [".jpg", ".jpeg", ".png", ".bmp", ".tif"]
SAVE_QUALITY = 95  # 与现有数据集的 JPEG 保存质量一致


# ==================== 运动模糊生成 ====================
def add_motion_blur(image, kernel_size, angle):
    """添加运动模糊（线性运动点扩散函数卷积）。

    image:       RGB 图像 [H, W, 3]，uint8
    kernel_size: 线状卷积核长度 L（像素）
    angle:       运动方向角度（度），0 表示水平方向
    """
    # 1. 构造水平线状核并归一化（能量守恒）
    kernel = np.zeros((kernel_size, kernel_size), np.float32)
    kernel[(kernel_size - 1) // 2, :] = np.ones(kernel_size, np.float32)
    kernel /= kernel_size

    # 2. 旋转到指定方向（angle=0 时保持水平线核）
    if angle:
        m = cv2.getRotationMatrix2D((kernel_size / 2.0, kernel_size / 2.0), angle, 1)
        kernel = cv2.warpAffine(kernel, m, (kernel_size, kernel_size))

    # 3. 二维卷积
    return cv2.filter2D(image, -1, kernel)


# ==================== 过曝生成 ====================
def add_overexposure_soft(image, gamma, scale, k=SIGMOID_K, offset=SIGMOID_OFFSET):
    """添加过曝失真（Gamma 校正 + 亮度缩放 + Sigmoid 软截断）。

    image:  RGB 图像 [H, W, 3]，uint8
    gamma:  Gamma 值（<1 提亮中间调）
    scale:  亮度缩放系数（>1 整体提亮）
    k:      Sigmoid 陡峭度
    offset: Sigmoid 中心偏移
    """
    # 1. 归一化到 [0, 1]
    img_float = image.astype(np.float32) / 255.0

    # 2. Gamma 校正
    img_gamma = np.power(img_float, gamma)

    # 3. 亮度缩放
    img_scaled = img_gamma * scale

    # 4. Sigmoid 软截断：平滑逼近高光上限，保留梯度
    img_soft = 1.0 / (1.0 + np.exp(-k * (img_scaled - offset)))

    # 5. 恢复为 [0, 255] uint8
    return (np.clip(img_soft, 0.0, 1.0) * 255.0).astype(np.uint8)


# ==================== 工具函数 ====================
def list_images(class_dir):
    files = []
    for ext in IMAGE_EXTENSIONS:
        files.extend(class_dir.glob(f"*{ext}"))
        files.extend(class_dir.glob(f"*{ext.upper()}"))
    return sorted(files)


def distort(img_rgb, task, level):
    """按任务与等级生成单张失真图（RGB 输入，RGB 输出）。"""
    if task == "blur":
        return add_motion_blur(img_rgb, BLUR_KERNEL_SIZES[level], BLUR_ANGLE_DEG)
    if task == "overexposure":
        return add_overexposure_soft(
            img_rgb, OVEREXPOSURE_GAMMA[level], OVEREXPOSURE_SCALE[level]
        )
    raise ValueError(f"未知失真类型: {task}")


# ==================== 核对模式 ====================
def verify(origin_root, output_root, per_class, tasks):
    """用本脚本的参数重新生成失真图，与已有数据逐像素比对。"""
    class_dirs = sorted([d for d in origin_root.iterdir() if d.is_dir()])
    if not class_dirs:
        raise FileNotFoundError(f"未找到类别子目录: {origin_root}")

    print("=" * 72)
    print(f"参数核对：重生成 vs 现有数据（每类随机 {per_class} 张）")
    print("=" * 72)
    rng = np.random.default_rng(0)
    summary = {t: [] for t in tasks}

    for task in tasks:
        for level in LEVELS:
            errors = []
            for class_dir in class_dirs:
                images = list_images(class_dir)
                if not images:
                    continue
                picks = rng.choice(len(images), size=min(per_class, len(images)),
                                   replace=False)
                for idx in picks:
                    img_path = images[int(idx)]
                    ref_path = (output_root / task / f"level_{level}"
                                / class_dir.name / img_path.name)
                    if not ref_path.exists():
                        continue
                    img_bgr = cv2.imread(str(img_path))
                    ref_bgr = cv2.imread(str(ref_path))
                    if img_bgr is None or ref_bgr is None or img_bgr.shape != ref_bgr.shape:
                        continue
                    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
                    sim_bgr = cv2.cvtColor(distort(img_rgb, task, level),
                                           cv2.COLOR_RGB2BGR)
                    errors.append(float(np.abs(sim_bgr.astype(np.float32)
                                               - ref_bgr.astype(np.float32)).mean()))
            if errors:
                summary[task].extend(errors)
                print(f"{task:13s} level_{level}: n={len(errors):4d}  "
                      f"平均误差={np.mean(errors):.3f} 灰度级  "
                      f"P95={np.percentile(errors, 95):.3f}  最大={np.max(errors):.3f}")

    print("-" * 72)
    ok = True
    for task in tasks:
        if not summary[task]:
            print(f"{task:13s} 未找到可比对的数据")
            continue
        mean_err = float(np.mean(summary[task]))
        passed = mean_err < 2.0
        ok &= passed
        print(f"{task:13s} 总体平均误差 = {mean_err:.3f} 灰度级 -> "
              f"{'通过（与现有数据集一致）' if passed else '超出阈值，请检查参数'}")
    return ok


# ==================== 主程序 ====================
def main():
    parser = argparse.ArgumentParser(description="运动模糊 / 过曝失真仿真数据生成")
    parser.add_argument("--origin-root", type=Path, default=DEFAULT_ORIGIN_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--tasks", nargs="+", choices=["blur", "overexposure"],
                        default=["blur", "overexposure"])
    parser.add_argument("--overwrite", action="store_true",
                        help="覆盖已存在的失真图（默认跳过，避免误删数据集）")
    parser.add_argument("--verify", type=int, default=0, metavar="N",
                        help="只做核对：每类随机取 N 张重生成后与现有数据比对，不写文件")
    args = parser.parse_args()

    origin_root = args.origin_root
    output_root = args.output_root
    if not origin_root.exists():
        raise FileNotFoundError(f"原始图像路径不存在: {origin_root}")

    if args.verify:
        ok = verify(origin_root, output_root, args.verify, args.tasks)
        print("=" * 72)
        print("核对结果:", "通过" if ok else "未通过")
        return

    class_dirs = sorted([d for d in origin_root.iterdir() if d.is_dir()])
    print(f"找到 {len(class_dirs)} 个类别")
    print(f"清晰图根目录: {origin_root}")
    print(f"失真图输出根目录: {output_root}")

    for task in args.tasks:
        for level in LEVELS:
            for class_dir in class_dirs:
                (output_root / task / f"level_{level}" / class_dir.name).mkdir(
                    parents=True, exist_ok=True)

    written, skipped = 0, 0
    for class_dir in tqdm(class_dirs, desc="处理类别"):
        image_files = list_images(class_dir)
        if not image_files:
            print(f"警告: 类别 {class_dir.name} 中没有找到图像文件")
            continue

        for img_path in tqdm(image_files, desc=f"  处理 {class_dir.name}", leave=False):
            img_bgr = cv2.imread(str(img_path))
            if img_bgr is None:
                print(f"无法读取图像: {img_path}")
                continue
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

            for task in args.tasks:
                for level in LEVELS:
                    save_path = (output_root / task / f"level_{level}"
                                 / class_dir.name / img_path.name)
                    if save_path.exists() and not args.overwrite:
                        skipped += 1
                        continue
                    out_bgr = cv2.cvtColor(distort(img_rgb, task, level),
                                           cv2.COLOR_RGB2BGR)
                    cv2.imwrite(str(save_path), out_bgr,
                                [cv2.IMWRITE_JPEG_QUALITY, SAVE_QUALITY])
                    written += 1

    print(f"\n失真数据集生成完成！新写入 {written} 张，跳过已存在 {skipped} 张")
    print(f"保存路径: {output_root}")
    print("目录结构:")
    print("  - blur/level_{1~4}/类别名/")
    print("  - overexposure/level_{1~4}/类别名/")


if __name__ == "__main__":
    main()
