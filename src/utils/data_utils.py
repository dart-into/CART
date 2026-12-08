from pathlib import Path
from collections import defaultdict
import random
random.seed(42)  # 固定种子

def get_origin_key(path, data_root):
    rel = path.relative_to(data_root)
    parts = rel.parts
    return f"{parts[2]}/{parts[3]}"   # 类别/文件名

def get_level_from_path(path):
    for p in path.parts:
        if p.startswith('level_'):
            return int(p.split('_')[1])
    raise ValueError(f"Cannot find level in path: {path}")

def build_pairs_by_level(distorted_dir, clean_root, data_root, level):
    """
    只构建指定等级的数据对
    level: 整数 2,3,4,5
    """
    dist_subdir = distorted_dir / f"level_{level}"
    if not dist_subdir.exists():
        raise FileNotFoundError(f"目录不存在: {dist_subdir}")
    dist_paths = list(dist_subdir.rglob("*.jpg")) + list(dist_subdir.rglob("*.png")) + \
                 list(dist_subdir.rglob("*.jpeg")) + list(dist_subdir.rglob("*.bmp"))
    origin_to_paths = defaultdict(list)
    for p in dist_paths:
        key = get_origin_key(p, data_root)
        origin_to_paths[key].append(p)
    all_keys = list(origin_to_paths.keys())
    random.shuffle(all_keys)
    n_total = len(all_keys)
    n_train = int(0.6 * n_total)
    n_val = int(0.2 * n_total)
    n_test = n_total - n_train - n_val
    train_keys = all_keys[:n_train]
    val_keys = all_keys[n_train:n_train+n_val]
    test_keys = all_keys[n_train+n_val:]

    def build_pairs(keys):
        pairs = []
        for key in keys:
            class_name, filename = key.split('/')
            clean_path = clean_root / class_name / filename
            if not clean_path.exists():
                clean_path = clean_path.with_suffix('.jpg')
            if not clean_path.exists():
                clean_path = clean_path.with_suffix('.png')
            if not clean_path.exists():
                raise FileNotFoundError(f"Clean image not found: {clean_path}")
            for dist_path in origin_to_paths[key]:
                level_idx = level - 2   # 2->0, 3->1, 4->2, 5->3
                pairs.append((dist_path, clean_path, level_idx))
        return pairs

    train_pairs = build_pairs(train_keys)
    val_pairs = build_pairs(val_keys)
    test_pairs = build_pairs(test_keys)
    print(f"等级 {level}: 原始图像源={n_total}, 训练={len(train_pairs)}, 验证={len(val_pairs)}, 测试={len(test_pairs)}")
    return train_pairs, val_pairs, test_pairs