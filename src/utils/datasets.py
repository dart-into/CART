import torch
from torch.utils.data import Dataset
from pathlib import Path
import torchvision.transforms.functional as TF
import random
import torchvision.transforms as transforms
from PIL import Image
import numpy as np

from config import CLEAN_ROOT, DISTORTED_ROOT, LABEL_ROOT


# Distorted/clean images are read-only inputs; labels are generated outputs.
DATA_ROOT = DISTORTED_ROOT

class RestorationDataset(Dataset):
    def __init__(self, pairs, transform=None, task="blur", split="train", return_patch_labels=False):
        self.pairs = pairs
        self.transform = transform
        self.task = task
        self.split = split
        self.return_patch_labels = return_patch_labels

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        dist_path, clean_path, level_idx = self.pairs[idx]
        # 加载图像
        dist_img = Image.open(dist_path).convert('RGB')
        clean_img = Image.open(clean_path).convert('RGB')
        if self.transform:
            seed = torch.randint(0, 2**32, (1,)).item()
            torch.manual_seed(seed)
            dist_img = self.transform(dist_img)
            torch.manual_seed(seed)
            clean_img = self.transform(clean_img)
        else:
            t = transforms.ToTensor()
            dist_img = t(dist_img)
            clean_img = t(clean_img)

        if self.return_patch_labels:
            # 根据失真路径构建标签路径
            rel = dist_path.relative_to(DATA_ROOT)
            label_path = LABEL_ROOT / rel.with_suffix('.npy')
            if label_path.exists():
                patch_labels = torch.from_numpy(np.load(label_path)).long()
            else:
                # 在线计算（较慢，建议预先生成）
                patch_labels = self._compute_patch_labels(dist_img, clean_img)
            return dist_img, clean_img, torch.tensor(level_idx, dtype=torch.long), patch_labels
        else:
            return dist_img, clean_img, torch.tensor(level_idx, dtype=torch.long)

    def _compute_patch_labels(self, dist, clean):
        """备用在线计算：与离线标签一致（8x8网格、SSIM四舍五入到4级）"""
        from skimage.metrics import structural_similarity as ssim
        H, W = dist.shape[1], dist.shape[2]
        feat_h, feat_w = 8, 8
        ph = H // feat_h
        pw = W // feat_w
        labels = torch.zeros(feat_h, feat_w, dtype=torch.long)
        for i in range(feat_h):
            for j in range(feat_w):
                d_patch = dist[:, i*ph:(i+1)*ph, j*pw:(j+1)*pw]
                c_patch = clean[:, i*ph:(i+1)*ph, j*pw:(j+1)*pw]
                d_np = d_patch.cpu().numpy().transpose(1,2,0)
                c_np = c_patch.cpu().numpy().transpose(1,2,0)
                s = ssim(c_np, d_np, channel_axis=2, data_range=1.0)
                if s > 0.95: lev = 1
                elif s > 0.85: lev = 2
                elif s > 0.70: lev = 3
                else: lev = 4
                labels[i, j] = lev
        return labels
