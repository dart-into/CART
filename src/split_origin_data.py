"""
数据划分（按样本分层抽样 6:2:2）
支持视角过滤：'all', 'front', 'back'
支持数据源：清晰图、失真图、通用复原图、去模糊过亮复原图、Lab解耦复原图
"""

import csv
import random
from pathlib import Path
from PIL import Image

from config import CLEAN_ROOT, CSV_ROOT, DISTORTED_ROOT, OUTPUT_ROOT

# ========== 配置 ==========
CLEAR_ROOT = CLEAN_ROOT
RESTORED_ROOT = OUTPUT_ROOT / "restored"
RESTORED_DEBLUR_ROOT = OUTPUT_ROOT / "restored_deblur"
RESTORED_OVEREXPOSURE_LAB_ROOT = OUTPUT_ROOT / "restored_overexposure_lab"
OUTPUT_CSV_DIR = CSV_ROOT

TASKS = ["blur", "overexposure"]
LEVELS = [2, 3, 4, 5]
TRAIN_RATIO = 0.6
VAL_RATIO = 0.2
TEST_RATIO = 0.2
RANDOM_SEED = 42
VIEW_MODE = 'all'  # 'all', 'front', 'back'

def validate_image(img_path):
    try:
        with Image.open(img_path) as img:
            img.verify()
        with Image.open(img_path) as img:
            img.load()
        return True
    except Exception:
        return False

def get_sample_id_and_view(filename):
    stem = Path(filename).stem
    parts = stem.split('_')
    if len(parts) >= 2 and parts[-1].isdigit() and parts[-2].isdigit():
        view_code = int(parts[-2])
        sample_id = '_'.join(parts[:-2] + [parts[-1]])
        return sample_id, view_code
    else:
        return stem, None

def split_clear_data_stratified_by_sample():
    class_samples = {}
    for cls_dir in CLEAR_ROOT.iterdir():
        if not cls_dir.is_dir():
            continue
        class_name = cls_dir.name
        class_samples[class_name] = {}
        for img_file in cls_dir.glob("*.*"):
            if img_file.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']:
                if validate_image(img_file):
                    sample_id, view_code = get_sample_id_and_view(img_file.name)
                    if sample_id is None:
                        continue
                    if VIEW_MODE == 'front' and view_code != 0:
                        continue
                    if VIEW_MODE == 'back' and view_code != 1:
                        continue
                    class_samples[class_name].setdefault(sample_id, []).append(img_file.name)

    train_samples, val_samples, test_samples = [], [], []
    for class_name, sample_dict in class_samples.items():
        sample_ids = list(sample_dict.keys())
        if not sample_ids:
            continue
        random.seed(RANDOM_SEED)
        random.shuffle(sample_ids)
        n = len(sample_ids)
        n_train = int(n * TRAIN_RATIO)
        n_val = int(n * VAL_RATIO)
        if n_train == 0 or n_val == 0:
            n_train = max(1, int(n * 0.6))
            n_val = max(1, int(n * 0.2))
            n_test = n - n_train - n_val
            if n_test < 1:
                n_train -= 1
                n_test = 1
        train_ids = sample_ids[:n_train]
        val_ids = sample_ids[n_train:n_train+n_val]
        test_ids = sample_ids[n_train+n_val:]
        for sid in train_ids:
            for fname in sample_dict[sid]:
                train_samples.append((class_name, fname, sid))
        for sid in val_ids:
            for fname in sample_dict[sid]:
                val_samples.append((class_name, fname, sid))
        for sid in test_ids:
            for fname in sample_dict[sid]:
                test_samples.append((class_name, fname, sid))
        print(f"类别 {class_name}: 总样本数 {n}, 训练 {n_train}, 验证 {n_val}, 测试 {len(test_ids)}")
    return train_samples, val_samples, test_samples

def generate_csv(samples, csv_path, mode='clear', task=None, level=None):
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['image_path', 'label'])
        for class_name, filename, _ in samples:
            if mode == 'clear':
                img_path = CLEAR_ROOT / class_name / filename
            elif mode == 'distorted':
                img_path = DISTORTED_ROOT / task / f"level_{level}" / class_name / filename
            elif mode == 'restored':
                img_path = RESTORED_ROOT / task / f"level_{level}" / class_name / filename
            elif mode == 'restored_deblur':
                img_path = RESTORED_DEBLUR_ROOT / task / f"level_{level}" / class_name / filename
            elif mode == 'restored_overexposure_lab':
                img_path = RESTORED_OVEREXPOSURE_LAB_ROOT / task / f"level_{level}" / class_name / filename
            else:
                raise ValueError(f"Invalid mode: {mode}")

            if not img_path.exists():
                print(f"警告：缺失图像 {img_path}，跳过")
                continue
            writer.writerow([str(img_path), class_name])

def main():
    OUTPUT_CSV_DIR.mkdir(parents=True, exist_ok=True)
    view_suffix = f"_{VIEW_MODE}" if VIEW_MODE != 'all' else ""

    print("开始分层抽样...")
    print(f"视角模式: {VIEW_MODE}")
    train_samples, val_samples, test_samples = split_clear_data_stratified_by_sample()
    print(f"总样本: 训练 {len(train_samples)}, 验证 {len(val_samples)}, 测试 {len(test_samples)}")

    # 清晰图
    print("\n生成清晰图CSV...")
    generate_csv(train_samples, OUTPUT_CSV_DIR / f"train_clear{view_suffix}.csv", mode='clear')
    generate_csv(val_samples, OUTPUT_CSV_DIR / f"val_clear{view_suffix}.csv", mode='clear')
    generate_csv(test_samples, OUTPUT_CSV_DIR / f"test_clear{view_suffix}.csv", mode='clear')

    # 失真图和通用复原图
    print("\n生成失真图和通用复原图CSV...")
    for task in TASKS:
        for level in LEVELS:
            generate_csv(train_samples, OUTPUT_CSV_DIR / f"train_distorted_{task}_level_{level}{view_suffix}.csv",
                         mode='distorted', task=task, level=level)
            generate_csv(val_samples, OUTPUT_CSV_DIR / f"val_distorted_{task}_level_{level}{view_suffix}.csv",
                         mode='distorted', task=task, level=level)
            generate_csv(test_samples, OUTPUT_CSV_DIR / f"test_distorted_{task}_level_{level}{view_suffix}.csv",
                         mode='distorted', task=task, level=level)

            generate_csv(train_samples, OUTPUT_CSV_DIR / f"train_restored_{task}_level_{level}{view_suffix}.csv",
                         mode='restored', task=task, level=level)
            generate_csv(val_samples, OUTPUT_CSV_DIR / f"val_restored_{task}_level_{level}{view_suffix}.csv",
                         mode='restored', task=task, level=level)
            generate_csv(test_samples, OUTPUT_CSV_DIR / f"test_restored_{task}_level_{level}{view_suffix}.csv",
                         mode='restored', task=task, level=level)

    # 去模糊过亮复原图（仅 overexposure）
    print("\n生成去模糊过亮复原图CSV...")
    task = "overexposure"
    for level in LEVELS:
        generate_csv(train_samples, OUTPUT_CSV_DIR / f"train_restored_deblur_level_{level}{view_suffix}.csv",
                     mode='restored_deblur', task=task, level=level)
        generate_csv(val_samples, OUTPUT_CSV_DIR / f"val_restored_deblur_level_{level}{view_suffix}.csv",
                     mode='restored_deblur', task=task, level=level)
        generate_csv(test_samples, OUTPUT_CSV_DIR / f"test_restored_deblur_level_{level}{view_suffix}.csv",
                     mode='restored_deblur', task=task, level=level)

    # ===== 新增：Lab解耦复原图（仅 overexposure） =====
    print("\n生成Lab解耦复原图CSV...")
    for level in LEVELS:
        generate_csv(train_samples, OUTPUT_CSV_DIR / f"train_restored_overexposure_lab_level_{level}{view_suffix}.csv",
                     mode='restored_overexposure_lab', task=task, level=level)
        generate_csv(val_samples, OUTPUT_CSV_DIR / f"val_restored_overexposure_lab_level_{level}{view_suffix}.csv",
                     mode='restored_overexposure_lab', task=task, level=level)
        generate_csv(test_samples, OUTPUT_CSV_DIR / f"test_restored_overexposure_lab_level_{level}{view_suffix}.csv",
                     mode='restored_overexposure_lab', task=task, level=level)

    print("\n所有CSV生成完毕！")
    print(f"输出目录: {OUTPUT_CSV_DIR}")

if __name__ == "__main__":
    main()
