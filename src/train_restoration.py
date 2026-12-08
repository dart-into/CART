"""
HybridAdaptiveNet - 自适应退出 + FEM + 动态损失权重（4级版本）
L1 / 复数频谱L1 / SSIM 三个权重均可学习，随训练动态变化
块级失真等级为1~4级，等级给出固定退出下界；测试时可依据块级收益预测，
仅在预测的下一层MSE降幅超过阈值时继续向更深解码器推进。
"""

import warnings
warnings.filterwarnings("ignore")

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
from pathlib import Path
from tqdm import tqdm
from skimage.metrics import structural_similarity
import numpy as np
import gc
import random
from kornia.losses import SSIMLoss

from config import CHECKPOINT_ROOT, CLEAN_ROOT, DISTORTED_ROOT, ensure_output_dirs

torch.backends.cudnn.benchmark = True


# ==================== 早退裁剪工具 ====================
def _crop_with_margin(t, r0, r1, c0, c1, m):
    """按行列范围裁剪张量并外扩 m 像素（越界截断），返回裁剪块与中心在原图中的位置。"""
    h, w = t.shape[-2], t.shape[-1]
    a0, a1 = max(0, r0 - m), min(h, r1 + m)
    b0, b1 = max(0, c0 - m), min(w, c1 + m)
    return t[:, :, a0:a1, b0:b1], (r0 - a0, r1 - a0, c0 - b0, c1 - b0)


# ==================== FEM 频域增强模块 ====================
class FEM(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU(inplace=True)

        self.fft_conv1 = nn.Conv2d(channels * 2, channels * 2, 1)
        self.fft_conv2 = nn.Conv2d(channels * 2, channels * 2, 1)
        self.gelu = nn.GELU()

    def forward(self, x):
        identity = x
        spatial = self.relu(self.bn1(self.conv1(x)))
        spatial = self.bn2(self.conv2(spatial))

        B, C, H, W = x.shape
        with torch.amp.autocast('cuda', enabled=False):
            x_fp32 = x.float()
            x_fft = torch.fft.rfft2(x_fp32, norm='ortho')
            real, imag = x_fft.real, x_fft.imag
            ri = torch.stack([real, imag], dim=-1)
            ri = ri.permute(0, 1, 4, 2, 3).reshape(B, C * 2, H, -1)
            ri = self.gelu(self.fft_conv1(ri))
            ri = self.fft_conv2(ri)
            ri = ri.reshape(B, C, 2, H, -1).permute(0, 1, 3, 4, 2)
            real_new, imag_new = ri[..., 0], ri[..., 1]
            x_fft_new = torch.complex(real_new, imag_new)
            freq = torch.fft.irfft2(x_fft_new, s=(H, W), norm='ortho')
            freq = freq.to(x.dtype)
        return identity + spatial + freq


# ==================== FiLM 条件调制 ====================
class FiLMLayer(nn.Module):
    def __init__(self, cond_dim, feat_dim):
        super().__init__()
        self.gamma_conv = nn.Conv2d(cond_dim, feat_dim, 1)
        self.beta_conv = nn.Conv2d(cond_dim, feat_dim, 1)

    def forward(self, x, cond):
        if cond.dim() == 2:
            B, C = cond.shape
            cond = cond.view(B, C, 1, 1).expand(-1, -1, x.shape[2], x.shape[3])
        elif cond.dim() == 4:
            if cond.shape[2:] != x.shape[2:]:
                cond = F.interpolate(cond, size=x.shape[2:], mode='bilinear', align_corners=False)
        return self.gamma_conv(cond) * x + self.beta_conv(cond)


# ==================== 子解码器 ====================
class FEMSubDecoder(nn.Module):
    def __init__(self, in_ch, out_ch, cond_dim, use_fem=True):
        super().__init__()
        self.film = FiLMLayer(cond_dim, in_ch)
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, 3, padding=1),
            nn.BatchNorm2d(in_ch), nn.ReLU(inplace=True)
        )
        self.fem = FEM(in_ch) if use_fem else nn.Identity()
        self.conv2 = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True)
        )

    def forward(self, x, cond, mask=None):
        x = self.film(x, cond)
        if mask is not None and mask.any():
            x_new = self.conv1(x)
            x_new = self.fem(x_new)
            x_new = self.conv2(x_new)
            x = torch.where(mask.unsqueeze(1), x, x_new)
        else:
            x = self.conv1(x)
            x = self.fem(x)
            x = self.conv2(x)
        return x


# ==================== 渐进上采样精修链 ====================
class ProgressiveUpsampleRefine(nn.Module):
    def __init__(self, in_ch, start_size, target_size=256):
        super().__init__()
        blocks = []
        ch = in_ch
        size = start_size
        while size < target_size:
            out_ch = max(ch // 2, 32)
            blocks.append(nn.Sequential(
                nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
                nn.Conv2d(ch, out_ch, 3, padding=1), nn.ReLU(inplace=True),
                nn.Conv2d(out_ch, out_ch, 3, padding=1), nn.ReLU(inplace=True)
            ))
            ch = out_ch
            size *= 2
        self.blocks = nn.ModuleList(blocks)
        self.out = nn.Sequential(
            nn.Conv2d(ch, 3, 3, padding=1),
            nn.Tanh()
        )

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return self.out(x)


# ==================== 块级深层收益预测器 ====================
class BlockBenefitHead(nn.Module):
    """Predict the relative MSE reduction of the next decoder level.

    Input is a decoder feature map. Training uses 8x8 block-wise average/max
    statistics; inference applies the same statistics to one block crop.
    Output unit is 10 percentage points of relative MSE reduction.
    """

    def __init__(self, in_channels):
        super().__init__()
        self.norm = nn.LayerNorm(in_channels * 2)
        self.mlp = nn.Sequential(
            nn.Linear(in_channels * 2, 64),
            nn.SiLU(inplace=True),
            nn.Linear(64, 1),
        )

    def forward(self, features, grid=None):
        if grid is None:
            average = F.adaptive_avg_pool2d(features, (1, 1))
            maximum = F.adaptive_max_pool2d(features, (1, 1))
            pooled = torch.cat([average, maximum], dim=1)
            pooled = pooled.flatten(2).transpose(1, 2)
            prediction = self.mlp(self.norm(pooled)).squeeze(-1)
            return prediction.mean(dim=1)

        average = F.adaptive_avg_pool2d(features, (grid, grid))
        maximum = F.adaptive_max_pool2d(features, (grid, grid))
        pooled = torch.cat([average, maximum], dim=1)
        pooled = pooled.flatten(2).transpose(1, 2)
        return self.mlp(self.norm(pooled)).squeeze(-1).view(
            features.shape[0], grid, grid
        )


# ==================== 主网络 ====================
class HybridAdaptiveNet(nn.Module):
    def __init__(self, num_classes=4, cond_dim=32):
        super().__init__()
        self.cond_dim = cond_dim
        self.num_classes = num_classes

        # ===== 编码器 =====
        self.enc1 = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True)
        )
        self.pool1 = nn.MaxPool2d(2)

        self.enc2 = nn.Sequential(
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True)
        )
        self.pool2 = nn.MaxPool2d(2)

        self.enc3 = nn.Sequential(
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(inplace=True)
        )
        self.pool3 = nn.MaxPool2d(2)

        self.enc4 = nn.Sequential(
            nn.Conv2d(256, 512, 3, padding=1), nn.BatchNorm2d(512), nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, padding=1), nn.BatchNorm2d(512), nn.ReLU(inplace=True)
        )
        self.pool4 = nn.MaxPool2d(2)

        self.bottleneck = nn.Sequential(
            nn.Conv2d(512, 512, 3, padding=1), nn.BatchNorm2d(512), nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, padding=1), nn.BatchNorm2d(512), nn.ReLU(inplace=True)
        )

        # ===== 分类头 =====
        self.cond_proj = nn.Sequential(
            nn.Conv2d(512, cond_dim, 1), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((8, 8))
        )
        # 块级失真等级由外部 DenseNet PDLA（train_pdla.py）提供：
        # 本网络不再包含块级分类头，cond_proj 仅用于 FiLM 的全局条件。
        # 推理时可传入 target_levels，或先设置 model.pdla = <DenseNet 块级分类器>
        self.pdla = None

        # ===== 外部上采样和跳跃连接 =====
        self.up4 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.up3 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.up2 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.up1 = nn.ConvTranspose2d(64, 32, 2, stride=2)

        self.skip4_conv = nn.Conv2d(512, 256, 1)
        self.skip3_conv = nn.Conv2d(256, 128, 1)
        self.skip2_conv = nn.Conv2d(128, 64, 1)
        self.skip1_conv = nn.Conv2d(64, 32, 1)

        # ===== 子解码器 =====
        self.dec4 = FEMSubDecoder(256, 256, cond_dim, use_fem=True)
        self.dec3 = FEMSubDecoder(128, 128, cond_dim, use_fem=True)
        self.dec2 = FEMSubDecoder(64, 64, cond_dim, use_fem=True)
        self.dec1 = FEMSubDecoder(32, 32, cond_dim, use_fem=True)

        # ===== 精修链 =====
        self.refine4 = ProgressiveUpsampleRefine(256, start_size=32, target_size=256)
        self.refine3 = ProgressiveUpsampleRefine(128, start_size=64, target_size=256)
        self.refine2 = ProgressiveUpsampleRefine(64, start_size=128, target_size=256)
        self.refine1 = nn.Sequential(
            nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(32, 3, 3, padding=1), nn.Tanh()
        )

        # ===== 退出深度表 =====
        # 块级失真等级1~4（1最轻、4最重）直接等于解码深度：
        # 失真最轻的块只经过1级解码器，失真最重的块走满4级解码器
        self.register_buffer('exit_depth',
                             torch.tensor([1, 2, 3, 4], dtype=torch.long))

        # 固定层级之后的逐块深层收益判断。三个头分别判断
        # depth 1->2、2->3、3->4 是否值得继续计算。
        self.benefit_heads = nn.ModuleList([
            BlockBenefitHead(256),
            BlockBenefitHead(128),
            BlockBenefitHead(64),
        ])

    def forward(
        self,
        x,
        force_full_depth=False,
        target_levels=None,
        use_gt_for_exit=False,
        mode="early",
        benefit_threshold=0.05,
        depth_blend_radius=0,
        return_aux=False,
    ):
        """mode 取值：
             "full"   —— 全深度推理（对比基线）
             "masked" —— 掩码自适应（整图算完再按块选择，计算量不下降）
             "early"  —— 真·逐块早退（按块分组执行，深层解码器不再对已退出的块计算）
             "threshold" —— 固定层级为下界，预测深层收益超过阈值才继续
        块级等级 target_levels 由 DenseNet PDLA 提供（0~3 类索引，8×8）。
        """
        if not force_full_depth and mode == "threshold":
            final_out = self._forward_threshold_exit(
                x,
                target_levels,
                benefit_threshold=benefit_threshold,
            )
            if return_aux:
                return None, None, final_out, None
            return None, None, final_out
        if not force_full_depth and mode == "masked_threshold":
            final_out, final_depth = self._forward_masked_threshold(
                x,
                target_levels,
                benefit_threshold=benefit_threshold,
                depth_blend_radius=depth_blend_radius,
                return_depths=True,
            )
            if return_aux:
                return None, None, final_out, {
                    "final_depths": final_depth,
                }
            return None, None, final_out
        if not force_full_depth and mode == "early":
            final_out, _ = self._forward_early_exit(x, target_levels)
            if return_aux:
                return None, None, final_out, None
            return None, None, final_out

        B = x.shape[0]
        H, W = x.shape[2], x.shape[3]

        # ===== 编码 =====
        e1 = self.enc1(x); p1 = self.pool1(e1)
        e2 = self.enc2(p1); p2 = self.pool2(e2)
        e3 = self.enc3(p2); p3 = self.pool3(e3)
        e4 = self.enc4(p3); p4 = self.pool4(e4)
        b = self.bottleneck(p4)

        # ===== 条件（仅用于 FiLM 调制） =====
        cond_feat = self.cond_proj(b)
        global_cond = cond_feat.mean(dim=[2, 3])

        # ===== 退出深度：由 DenseNet PDLA 的块级等级图决定 =====
        if force_full_depth:
            depths = torch.full((B, 8, 8), 4, dtype=torch.long, device=x.device)
        else:
            depths = self.exit_depth[self._resolve_levels(x, target_levels)]

        # ===== 逐层解码 =====
        # ---- Decoder 4 ----
        d4 = self.up4(b) + self.skip4_conv(e4)
        mask_32 = F.interpolate(
            torch.zeros(B, 8, 8, dtype=torch.bool, device=x.device).float().unsqueeze(1),
            size=(32, 32), mode='nearest').squeeze(1).bool()
        d4 = self.dec4(d4, global_cond, mask_32)
        res4 = self.refine4(d4)
        o4 = torch.clamp(x + res4, 0.0, 1.0)

        depths_32 = F.interpolate(depths.float().unsqueeze(1), size=(32, 32),
                                   mode='nearest').squeeze(1).long()
        mask_32 = depths_32 <= 1

        # ---- Decoder 3 ----
        d3 = self.up3(d4) + self.skip3_conv(e3)
        mask_64 = F.interpolate(mask_32.float().unsqueeze(1), size=(64, 64),
                                 mode='nearest').squeeze(1).bool()
        d3 = self.dec3(d3, global_cond, mask_64)
        res3 = self.refine3(d3)
        o3 = torch.clamp(x + res3, 0.0, 1.0)

        depths_64 = F.interpolate(depths.float().unsqueeze(1), size=(64, 64),
                                   mode='nearest').squeeze(1).long()
        mask_64 = depths_64 <= 2

        # ---- Decoder 2 ----
        d2 = self.up2(d3) + self.skip2_conv(e2)
        mask_128 = F.interpolate(mask_64.float().unsqueeze(1), size=(128, 128),
                                  mode='nearest').squeeze(1).bool()
        d2 = self.dec2(d2, global_cond, mask_128)
        res2 = self.refine2(d2)
        o2 = torch.clamp(x + res2, 0.0, 1.0)

        depths_128 = F.interpolate(depths.float().unsqueeze(1), size=(128, 128),
                                    mode='nearest').squeeze(1).long()
        mask_128 = depths_128 <= 3

        # ---- Decoder 1 ----
        d1 = self.up1(d2) + self.skip1_conv(e1)
        mask_256 = F.interpolate(mask_128.float().unsqueeze(1), size=(256, 256),
                                  mode='nearest').squeeze(1).bool()
        d1 = self.dec1(d1, global_cond, mask_256)
        res1 = self.refine1(d1)
        o1 = torch.clamp(x + res1, 0.0, 1.0)

        outputs = [o1, o2, o3, o4]
        final_out = self._compose_depth_outputs(
            outputs,
            depths,
            (H, W),
            depth_blend_radius,
        )
        if return_aux:
            return outputs, None, final_out, {
                "features": [d4, d3, d2],
                "base_depths": depths,
            }
        return outputs, None, final_out

    def _smooth_depth_masks(
        self,
        depths,
        size,
        radius,
    ):
        """Create normalized depth masks with a smooth boundary band."""
        indices = (depths.long() - 1).clamp(0, 3)
        one_hot = F.one_hot(indices, num_classes=4)
        one_hot = one_hot.permute(0, 3, 1, 2).float()
        masks = F.interpolate(one_hot, size=size, mode="nearest")
        if radius <= 0:
            return masks

        coordinates = torch.arange(
            -radius,
            radius + 1,
            device=masks.device,
            dtype=torch.float32,
        )
        sigma = max(radius / 2.0, 1.0)
        kernel_1d = torch.exp(
            -(coordinates.square()) / (2.0 * sigma * sigma)
        )
        kernel_1d = kernel_1d / kernel_1d.sum().clamp_min(1e-8)
        kernel = torch.outer(kernel_1d, kernel_1d)
        kernel = kernel.view(
            1,
            1,
            2 * radius + 1,
            2 * radius + 1,
        ).repeat(4, 1, 1, 1)
        masks = F.pad(
            masks,
            (radius, radius, radius, radius),
            mode="replicate",
        )
        masks = F.conv2d(masks, kernel, groups=4)
        return masks / masks.sum(dim=1, keepdim=True).clamp_min(1e-6)

    def _compose_depth_outputs(
        self,
        outputs,
        depths,
        size,
        depth_blend_radius,
    ):
        masks = self._smooth_depth_masks(
            depths,
            size,
            depth_blend_radius,
        )
        return (
            masks[:, 0:1] * outputs[3]
            + masks[:, 1:2] * outputs[2]
            + masks[:, 2:3] * outputs[1]
            + masks[:, 3:4] * outputs[0]
        )

    def _forward_masked_threshold(
        self,
        x,
        target_levels=None,
        benefit_threshold=0.05,
        depth_blend_radius=0,
        return_depths=False,
    ):
        """Whole-image vectorized threshold inference.

        All decoder levels use fixed tensor shapes. The same benefit heads and
        threshold choose one hard exit depth per 8x8 block.
        """
        B, _, H, W = x.shape
        e1 = self.enc1(x); p1 = self.pool1(e1)
        e2 = self.enc2(p1); p2 = self.pool2(e2)
        e3 = self.enc3(p2); p3 = self.pool3(e3)
        e4 = self.enc4(p3); p4 = self.pool4(e4)
        b = self.bottleneck(p4)
        cond_feat = self.cond_proj(b)
        global_cond = cond_feat.mean(dim=[2, 3])
        base_depths = self.exit_depth[
            self._resolve_levels(x, target_levels)
        ]

        d4 = self.up4(b) + self.skip4_conv(e4)
        d4 = self.dec4(d4, global_cond)
        o4 = torch.clamp(x + self.refine4(d4), 0.0, 1.0)

        d3 = self.up3(d4) + self.skip3_conv(e3)
        d3 = self.dec3(d3, global_cond)
        o3 = torch.clamp(x + self.refine3(d3), 0.0, 1.0)

        d2 = self.up2(d3) + self.skip2_conv(e2)
        d2 = self.dec2(d2, global_cond)
        o2 = torch.clamp(x + self.refine2(d2), 0.0, 1.0)

        d1 = self.up1(d2) + self.skip1_conv(e1)
        d1 = self.dec1(d1, global_cond)
        o1 = torch.clamp(x + self.refine1(d1), 0.0, 1.0)

        gain1 = self.benefit_heads[0](d4, grid=8)
        gain2 = self.benefit_heads[1](d3, grid=8)
        gain3 = self.benefit_heads[2](d2, grid=8)
        final_depth = torch.ones_like(base_depths)
        advance = (base_depths > 1) | (gain1 > benefit_threshold)
        final_depth = torch.where(advance, 2, final_depth)
        advance = (final_depth == 2) & (
            (base_depths > 2) | (gain2 > benefit_threshold)
        )
        final_depth = torch.where(advance, 3, final_depth)
        advance = (final_depth == 3) & (
            (base_depths > 3) | (gain3 > benefit_threshold)
        )
        final_depth = torch.where(advance, 4, final_depth)

        output = self._compose_depth_outputs(
            [o1, o2, o3, o4],
            final_depth,
            (H, W),
            depth_blend_radius,
        )
        if return_depths:
            return output, final_depth
        return output

    def _resolve_levels(self, x, target_levels):
        """块级等级：优先用传入的等级图（DenseNet PDLA 的输出），否则调用注入的 PDLA。"""
        if target_levels is not None:
            return target_levels.view(x.shape[0], 8, 8).long()
        pdla = getattr(self, "pdla", None)
        if pdla is None:
            raise ValueError("RN 不再自行预测块级等级：请传入 target_levels，"
                             "或先设置 model.pdla = <DenseNet 块级分类器>")
        return pdla(x).argmax(dim=1)          # (B, 8, 8)，0~3 类索引

    def _forward_early_exit(self, x, target_levels=None, margin=2):
        """真·逐块自适应早退：按块级深度分组，只对需要的块执行深层解码器。

        与掩码路径的区别：
          (1) 深层解码器不再对已退出的块做任何运算，计算量真实下降；
          (2) 每个图像块的输出只取自身深度对应的结果，不做加权混合。
        margin 为 32×32 特征图上的外扩像素数（1 特征像素 = 8 图像像素）。
        """
        b, _, H, W = x.shape
        e1 = self.enc1(x); p1 = self.pool1(e1)
        e2 = self.enc2(p1); p2 = self.pool2(e2)
        e3 = self.enc3(p2); p3 = self.pool3(e3)
        e4 = self.enc4(p3); p4 = self.pool4(e4)
        bot = self.bottleneck(p4)

        cond_feat = self.cond_proj(bot)
        global_cond = cond_feat.mean(dim=[2, 3])
        depths = self.exit_depth[self._resolve_levels(x, target_levels)]

        # 第一级解码：所有块都需要，在 32×32 上计算，代价很小
        d4 = self.up4(bot) + self.skip4_conv(e4)
        d4 = self.dec4(d4, global_cond)

        out = torch.zeros_like(x)
        refine = {1: self.refine4, 2: self.refine3, 3: self.refine2, 4: self.refine1}
        for bi in range(b):
            for g in (1, 2, 3, 4):
                rows, cols = torch.where(depths[bi] == g)
                for r, c in zip(rows.tolist(), cols.tolist()):
                    d, _ = _crop_with_margin(d4[bi:bi + 1], 4 * r, 4 * r + 4,
                                             4 * c, 4 * c + 4, margin)
                    if g >= 2:
                        sk, _ = _crop_with_margin(e3[bi:bi + 1], 8 * r, 8 * r + 8,
                                                  8 * c, 8 * c + 8, 2 * margin)
                        d = self.up3(d) + self.skip3_conv(sk)
                        d = self.dec3(d, global_cond[bi:bi + 1])
                    if g >= 3:
                        sk, _ = _crop_with_margin(e2[bi:bi + 1], 16 * r, 16 * r + 16,
                                                  16 * c, 16 * c + 16, 4 * margin)
                        d = self.up2(d) + self.skip2_conv(sk)
                        d = self.dec2(d, global_cond[bi:bi + 1])
                    if g == 4:
                        sk, _ = _crop_with_margin(e1[bi:bi + 1], 32 * r, 32 * r + 32,
                                                  32 * c, 32 * c + 32, 8 * margin)
                        d = self.up1(d) + self.skip1_conv(sk)
                        d = self.dec1(d, global_cond[bi:bi + 1])
                    res = refine[g](d)
                    xc, (a0, a1, b0, b1) = _crop_with_margin(
                        x[bi:bi + 1], 32 * r, 32 * r + 32, 32 * c, 32 * c + 32, 8 * margin)
                    blk = torch.clamp(xc + res, 0.0, 1.0)
                    out[bi:bi + 1, :, 32 * r:32 * r + 32, 32 * c:32 * c + 32] = \
                        blk[:, :, a0:a1, b0:b1]
        return out, None

    def _forward_threshold_exit_reference(
        self,
        x,
        target_levels=None,
        benefit_threshold=0.05,
        margin=2,
    ):
        """Start from the fixed block depth and extend only when predicted gain passes."""
        b, _, H, W = x.shape
        e1 = self.enc1(x); p1 = self.pool1(e1)
        e2 = self.enc2(p1); p2 = self.pool2(e2)
        e3 = self.enc3(p2); p3 = self.pool3(e3)
        e4 = self.enc4(p3); p4 = self.pool4(e4)
        bot = self.bottleneck(p4)

        cond_feat = self.cond_proj(bot)
        global_cond = cond_feat.mean(dim=[2, 3])
        base_depths = self.exit_depth[self._resolve_levels(x, target_levels)]

        d4 = self.up4(bot) + self.skip4_conv(e4)
        d4 = self.dec4(d4, global_cond)
        out = torch.zeros_like(x)
        refine = {
            1: self.refine4,
            2: self.refine3,
            3: self.refine2,
            4: self.refine1,
        }

        def advance_block(feature, depth, row, column, batch_index):
            if depth == 1:
                skip, _ = _crop_with_margin(
                    e3[batch_index:batch_index + 1],
                    8 * row,
                    8 * row + 8,
                    8 * column,
                    8 * column + 8,
                    2 * margin,
                )
                feature = self.up3(feature) + self.skip3_conv(skip)
                return self.dec3(
                    feature,
                    global_cond[batch_index:batch_index + 1],
                )
            if depth == 2:
                skip, _ = _crop_with_margin(
                    e2[batch_index:batch_index + 1],
                    16 * row,
                    16 * row + 16,
                    16 * column,
                    16 * column + 16,
                    4 * margin,
                )
                feature = self.up2(feature) + self.skip2_conv(skip)
                return self.dec2(
                    feature,
                    global_cond[batch_index:batch_index + 1],
                )
            if depth == 3:
                skip, _ = _crop_with_margin(
                    e1[batch_index:batch_index + 1],
                    32 * row,
                    32 * row + 32,
                    32 * column,
                    32 * column + 32,
                    8 * margin,
                )
                feature = self.up1(feature) + self.skip1_conv(skip)
                return self.dec1(
                    feature,
                    global_cond[batch_index:batch_index + 1],
                )
            return feature

        for batch_index in range(b):
            for row in range(8):
                for column in range(8):
                    depth = int(base_depths[batch_index, row, column])
                    feature, _ = _crop_with_margin(
                        d4[batch_index:batch_index + 1],
                        4 * row,
                        4 * row + 4,
                        4 * column,
                        4 * column + 4,
                        margin,
                    )
                    current_depth = 1
                    while current_depth < depth:
                        feature = advance_block(
                            feature,
                            current_depth,
                            row,
                            column,
                            batch_index,
                        )
                        current_depth += 1

                    while current_depth < 4:
                        center_size = feature.shape[-2] // 2
                        center_offset = (feature.shape[-2] - center_size) // 2
                        center_feature = feature[
                            ...,
                            center_offset:center_offset + center_size,
                            center_offset:center_offset + center_size,
                        ]
                        predicted_gain = self.benefit_heads[
                            current_depth - 1
                        ](center_feature)
                        if float(predicted_gain) <= benefit_threshold:
                            break
                        feature = advance_block(
                            feature,
                            current_depth,
                            row,
                            column,
                            batch_index,
                        )
                        current_depth += 1

                    residual = refine[current_depth](feature)
                    source, (a0, a1, b0, b1) = _crop_with_margin(
                        x[batch_index:batch_index + 1],
                        32 * row,
                        32 * row + 32,
                        32 * column,
                        32 * column + 32,
                        8 * margin,
                    )
                    block = torch.clamp(source + residual, 0.0, 1.0)
                    out[
                        batch_index:batch_index + 1,
                        :,
                        32 * row:32 * row + 32,
                        32 * column:32 * column + 32,
                    ] = block[:, :, a0:a1, b0:b1]
        return out

    def _forward_threshold_exit(
        self,
        x,
        target_levels=None,
        benefit_threshold=0.05,
        margin=2,
    ):
        """Vectorized threshold exit with identical block crops and decisions.

        Blocks are grouped by crop shape and decoder stage. This replaces
        hundreds of single-block GPU calls with a small number of batched calls.
        """
        b, _, _, _ = x.shape
        blocks_per_image = 64
        total_blocks = b * blocks_per_image
        e1 = self.enc1(x); p1 = self.pool1(e1)
        e2 = self.enc2(p1); p2 = self.pool2(e2)
        e3 = self.enc3(p2); p3 = self.pool3(e3)
        e4 = self.enc4(p3); p4 = self.pool4(e4)
        bot = self.bottleneck(p4)

        cond_feat = self.cond_proj(bot)
        global_cond = cond_feat.mean(dim=[2, 3])
        base_depths = self.exit_depth[
            self._resolve_levels(x, target_levels)
        ].reshape(-1)

        d4 = self.up4(bot) + self.skip4_conv(e4)
        d4 = self.dec4(d4, global_cond)
        refine = {
            1: self.refine4,
            2: self.refine3,
            3: self.refine2,
            4: self.refine1,
        }

        def group_crops(tensor, center_size, margin_size):
            groups = {}
            for block_index in range(total_blocks):
                batch_index = block_index // blocks_per_image
                grid_index = block_index % blocks_per_image
                row, column = divmod(grid_index, 8)
                crop, offsets = _crop_with_margin(
                    tensor[batch_index:batch_index + 1],
                    center_size * row,
                    center_size * (row + 1),
                    center_size * column,
                    center_size * (column + 1),
                    margin_size,
                )
                key = tuple(crop.shape[-2:])
                groups.setdefault(key, []).append(
                    (block_index, crop[0], offsets, row, column)
                )
            return {
                shape: (
                    torch.stack([item[1] for item in items], dim=0),
                    [item[0] for item in items],
                    [item[2] for item in items],
                    [item[3] for item in items],
                    [item[4] for item in items],
                )
                for shape, items in groups.items()
            }

        def split_predictions(features):
            height, width = features.shape[-2:]
            center_height = height // 2
            center_width = width // 2
            top = (height - center_height) // 2
            left = (width - center_width) // 2
            return features[
                ...,
                top:top + center_height,
                left:left + center_width,
            ]

        def gather_skips(indices, depth):
            if depth == 1:
                source, center, margin_size = e3, 8, 2 * margin
            elif depth == 2:
                source, center, margin_size = e2, 16, 4 * margin
            else:
                source, center, margin_size = e1, 32, 8 * margin
            crops = []
            for block_index in indices:
                batch_index = block_index // blocks_per_image
                grid_index = block_index % blocks_per_image
                row, column = divmod(grid_index, 8)
                crop, _ = _crop_with_margin(
                    source[batch_index:batch_index + 1],
                    center * row,
                    center * (row + 1),
                    center * column,
                    center * (column + 1),
                    margin_size,
                )
                crops.append(crop[0])
            return torch.stack(crops, dim=0)

        def advance(features, indices, depth):
            cond = global_cond[
                torch.tensor(
                    [index // blocks_per_image for index in indices],
                    device=x.device,
                    dtype=torch.long,
                )
            ]
            skip = gather_skips(indices, depth)
            if depth == 1:
                return self.dec3(
                    self.up3(features) + self.skip3_conv(skip),
                    cond,
                )
            if depth == 2:
                return self.dec2(
                    self.up2(features) + self.skip2_conv(skip),
                    cond,
                )
            return self.dec1(
                self.up1(features) + self.skip1_conv(skip),
                cond,
            )

        current_groups = group_crops(d4, 4, margin)
        final_features = [None] * total_blocks
        final_depths = torch.zeros(
            total_blocks,
            dtype=torch.long,
            device=x.device,
        )

        for depth in (1, 2, 3):
            next_groups = {}
            for features, indices, _, _, _ in current_groups.values():
                index_tensor = torch.tensor(
                    indices,
                    device=x.device,
                    dtype=torch.long,
                )
                base = base_depths[index_tensor]
                if depth == 1:
                    predicted_gain = self.benefit_heads[0](
                        split_predictions(features)
                    )
                elif depth == 2:
                    predicted_gain = self.benefit_heads[1](
                        split_predictions(features)
                    )
                else:
                    predicted_gain = self.benefit_heads[2](
                        split_predictions(features)
                    )
                advance_mask = (base > depth) | (
                    predicted_gain > benefit_threshold
                )
                stop_positions = torch.where(~advance_mask)[0]
                advance_positions = torch.where(advance_mask)[0]
                for position in stop_positions.tolist():
                    block_index = indices[position]
                    final_features[block_index] = features[position]
                    final_depths[block_index] = depth
                if advance_positions.numel() == 0:
                    continue
                kept_indices = [
                    indices[position]
                    for position in advance_positions.tolist()
                ]
                next_features = advance(
                    features[advance_positions],
                    kept_indices,
                    depth,
                )
                key = tuple(next_features.shape[-2:])
                next_groups.setdefault(key, []).append(
                    (next_features, kept_indices)
                )
            current_groups = {}
            for key, items in next_groups.items():
                features = torch.cat([item[0] for item in items], dim=0)
                indices = sum((item[1] for item in items), [])
                current_groups[key] = (features, indices, None, None, None)

        for features, indices, _, _, _ in current_groups.values():
            for position, block_index in enumerate(indices):
                final_features[block_index] = features[position]
                final_depths[block_index] = 4

        final_groups = {}
        final_depth_values = final_depths.detach().cpu().tolist()
        for block_index, feature in enumerate(final_features):
            depth = final_depth_values[block_index]
            key = (depth, tuple(feature.shape[-2:]))
            final_groups.setdefault(key, []).append((block_index, feature))

        final_pixels = [None] * total_blocks
        for (depth, _), items in final_groups.items():
            indices = [item[0] for item in items]
            features = torch.stack([item[1] for item in items], dim=0)
            residual = refine[depth](features)
            source_crops = []
            offsets = []
            for block_index in indices:
                batch_index = block_index // blocks_per_image
                grid_index = block_index % blocks_per_image
                row, column = divmod(grid_index, 8)
                crop, offset = _crop_with_margin(
                    x[batch_index:batch_index + 1],
                    32 * row,
                    32 * (row + 1),
                    32 * column,
                    32 * (column + 1),
                    8 * margin,
                )
                source_crops.append(crop[0])
                offsets.append(offset)
            source = torch.stack(source_crops, dim=0)
            blocks = torch.clamp(source + residual, 0.0, 1.0)
            for position, (block_index, offset) in enumerate(
                zip(indices, offsets)
            ):
                a0, a1, b0, b1 = offset
                final_pixels[block_index] = blocks[
                    position, :, a0:a1, b0:b1
                ]

        output = torch.stack(final_pixels, dim=0).view(
            b, 8, 8, 3, 32, 32
        )
        return output.permute(0, 3, 1, 4, 2, 5).reshape(
            b, 3, 256, 256
        )

    @staticmethod
    def _block_mse(prediction, target, grid=8):
        error = (prediction.float() - target.float()).square().mean(
            dim=1,
            keepdim=True,
        )
        return F.adaptive_avg_pool2d(error, (grid, grid)).squeeze(1)

    @staticmethod
    def _gradient_magnitude(image):
        gray = (
            0.2989 * image[:, 0:1]
            + 0.5870 * image[:, 1:2]
            + 0.1140 * image[:, 2:3]
        )
        sobel_x = torch.tensor(
            [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
            dtype=image.dtype,
            device=image.device,
        ).view(1, 1, 3, 3)
        sobel_y = torch.tensor(
            [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],
            dtype=image.dtype,
            device=image.device,
        ).view(1, 1, 3, 3)
        gx = F.conv2d(gray, sobel_x, padding=1)
        gy = F.conv2d(gray, sobel_y, padding=1)
        return torch.sqrt(gx.square() + gy.square() + 1e-8)

    @classmethod
    def _block_texture_error(cls, prediction, target, grid=8):
        pred_grad = cls._gradient_magnitude(prediction.float())
        target_grad = cls._gradient_magnitude(target.float())
        error = (pred_grad - target_grad).abs()
        return F.adaptive_avg_pool2d(error, (grid, grid)).squeeze(1)

    def benefit_loss(
        self,
        aux,
        outputs,
        clean,
        grid=8,
        texture_weight=0.0,
    ):
        """Learn the no-reference predictor used by threshold exit."""
        if aux is None:
            return outputs[0].new_zeros(())
        features = aux["features"]
        base_depths = aux["base_depths"].long()
        # outputs are [depth4, depth3, depth2, depth1].
        prediction_by_depth = [outputs[3], outputs[2], outputs[1], outputs[0]]
        losses = []
        for index, feature in enumerate(features):
            current_depth = index + 1
            current_error = self._block_mse(
                prediction_by_depth[current_depth - 1],
                clean,
                grid,
            )
            next_error = self._block_mse(
                prediction_by_depth[current_depth],
                clean,
                grid,
            )
            target = (
                (current_error - next_error)
                / (current_error + 1e-4)
                * 100.0
            ).clamp(-20.0, 20.0) / 10.0
            if texture_weight > 0:
                current_texture = self._block_texture_error(
                    prediction_by_depth[current_depth - 1],
                    clean,
                    grid,
                )
                next_texture = self._block_texture_error(
                    prediction_by_depth[current_depth],
                    clean,
                    grid,
                )
                texture_target = (
                    (current_texture - next_texture)
                    / (current_texture + 1e-4)
                    * 100.0
                ).clamp(-20.0, 20.0) / 10.0
                target = (
                    (1.0 - texture_weight) * target
                    + texture_weight * texture_target
                )
            prediction = self.benefit_heads[index](feature, grid=grid)
            mask = base_depths <= current_depth
            if mask.any():
                losses.append(
                    F.smooth_l1_loss(
                        prediction[mask],
                        target.detach()[mask],
                        beta=1.0,
                    )
                )
        if not losses:
            return outputs[0].new_zeros(())
        return torch.stack(losses).mean()


# ==================== 数据增强 ====================
class RandomBlur:
    def __init__(self, kernel_size=5, sigma=(0.5, 1.5)):
        self.kernel_size = kernel_size
        self.sigma = sigma

    def __call__(self, img):
        if random.random() > 0.5:
            sigma = random.uniform(*self.sigma)
            return transforms.GaussianBlur(kernel_size=self.kernel_size, sigma=sigma)(img)
        return img


# ==================== 频域损失 ====================
class FrequencyL1Loss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, pred, target):
        pred_fft = torch.fft.rfft2(pred, norm='ortho')
        target_fft = torch.fft.rfft2(target, norm='ortho')
        # Complex-spectrum L1 constrains both amplitude and phase.
        return torch.mean(torch.abs(pred_fft - target_fft))


# ==================== 动态权重的组合损失 ====================
class CombinedLoss(nn.Module):
    """
    三个权重均可学习：
        w_l1   初始 1.00
        w_freq 初始 1.00
        w_ssim 初始 1.00
    使用 log 参数化：w = exp(log_w)，保证始终为正

    为什么三项初值都用 1.00：
        实测三项损失在训练后期的数值量级基本相同
        （L1≈0.0061、频域L1≈0.0071、SSIM≈0.0067），
        因此标称权重直接决定实际贡献比例。原先的 (1.0, 0.01, 0.05)
        会让 L1 占总损失约 94%、SSIM 约 5%、频域项仅约 1%，
        等于频域项几乎没被启用；统一为 1.0 后三项贡献各约 1/3，
        才是真正意义上的加权组合。
    """
    def __init__(self, init_l1=1.0, init_freq=1.0, init_ssim=1.0,
                 learnable=True, reg_lambda=0.01,
                 use_freq=True, use_ssim=True):
        super().__init__()
        self.l1 = nn.L1Loss()
        self.ssim = SSIMLoss(window_size=11, reduction='mean')
        self.freq_l1 = FrequencyL1Loss()
        self.learnable = learnable
        self.reg_lambda = reg_lambda
        # 消融开关：关掉某项后该项权重记为 0，既不参与损失也不参与正则
        self.use_freq = use_freq
        self.use_ssim = use_ssim

        init_l1 = float(init_l1)
        init_freq = float(init_freq)
        init_ssim = float(init_ssim)

        if learnable:
            self.log_w_l1 = nn.Parameter(torch.tensor(np.log(init_l1), dtype=torch.float32))
            self.log_w_freq = nn.Parameter(torch.tensor(np.log(init_freq), dtype=torch.float32))
            self.log_w_ssim = nn.Parameter(torch.tensor(np.log(init_ssim), dtype=torch.float32))
            # 保存初始值用于正则化
            self.register_buffer('init_log_l1', torch.tensor(np.log(init_l1)))
            self.register_buffer('init_log_freq', torch.tensor(np.log(init_freq)))
            self.register_buffer('init_log_ssim', torch.tensor(np.log(init_ssim)))
        else:
            self.register_buffer('log_w_l1', torch.tensor(np.log(init_l1)))
            self.register_buffer('log_w_freq', torch.tensor(np.log(init_freq)))
            self.register_buffer('log_w_ssim', torch.tensor(np.log(init_ssim)))

    @property
    def w_l1(self):
        return torch.exp(self.log_w_l1)

    @property
    def w_freq(self):
        return torch.exp(self.log_w_freq)

    @property
    def w_ssim(self):
        return torch.exp(self.log_w_ssim)

    def forward(self, pred_list, target, weights=None):
        if weights is None:
            weights = [0.15, 0.25, 0.25, 0.35]

        w_l1 = self.w_l1
        w_freq = self.w_freq if self.use_freq else 0.0
        w_ssim = self.w_ssim if self.use_ssim else 0.0

        total = 0.0
        for i, pred in enumerate(pred_list):
            if pred is None:
                continue
            if pred.shape[2:] != target.shape[2:]:
                pred = F.interpolate(pred, size=target.shape[2:], mode='bilinear')

            l1 = self.l1(pred, target)
            freq = self.freq_l1(pred, target)
            # 【必须在 fp32 下计算】AMP 的 fp16 会让 SSIM 的局部方差灾难性抵消：
            # 实测同一对真实图像 (1-SSIM)/2 会从 0.0155 膨胀到 0.2003（约 13 倍），
            # 且大小关系被破坏（失真图被判得比好复原还优），训练会被带偏。
            with torch.amp.autocast('cuda', enabled=False):
                ssim_loss = self.ssim(pred.float(), target.float())

            total += weights[i] * (w_l1 * l1 + w_freq * freq + w_ssim * ssim_loss)

        # 正则化：防止权重跑太远
        if self.learnable and self.reg_lambda > 0:
            reg = self.reg_lambda * (
                (self.log_w_l1 - self.init_log_l1) ** 2 +
                ((self.log_w_freq - self.init_log_freq) ** 2 if self.use_freq else 0.0) +
                ((self.log_w_ssim - self.init_log_ssim) ** 2 if self.use_ssim else 0.0)
            )
            total = total + reg

        return total


# ==================== SSIM评估 ====================
def compute_ssim(
    model,
    loader,
    device,
    force_full_depth=False,
    mode=None,
    desc=None,
    benefit_threshold=0.05,
    depth_blend_radius=0,
):
    model.eval()
    ssim_list = []
    previous_benchmark = torch.backends.cudnn.benchmark
    # Crop-based threshold exit has many one-off spatial shapes. Benchmark
    # mode repeatedly searches algorithms for them and is much slower.
    torch.backends.cudnn.benchmark = False
    try:
        with torch.no_grad():
            for batch in tqdm(
                loader,
                desc=desc,
                leave=False,
                disable=(desc is None),
                mininterval=15.0,
                maxinterval=30.0,
            ):
                dist = batch[0].to(device)
                clean = batch[1].to(device)
                kwargs = dict(force_full_depth=force_full_depth,
                              target_levels=(batch[3].to(device).long() - 1)
                              if len(batch) >= 4 else None)
                kwargs["depth_blend_radius"] = depth_blend_radius
                if mode is not None:
                    kwargs["mode"] = mode
                if mode == "threshold":
                    kwargs["benefit_threshold"] = benefit_threshold
                _, _, final = model(dist, **kwargs)
                if final is None:
                    continue
                pred_np = final.cpu().numpy().transpose(0, 2, 3, 1)
                targ_np = clean.cpu().numpy().transpose(0, 2, 3, 1)
                pred_np = np.clip(pred_np, 0, 1)
                targ_np = np.clip(targ_np, 0, 1)
                pred_uint8 = (pred_np * 255).astype(np.uint8)
                targ_uint8 = (targ_np * 255).astype(np.uint8)
                for i in range(dist.size(0)):
                    ssim = structural_similarity(
                        targ_uint8[i],
                        pred_uint8[i],
                        channel_axis=2,
                        data_range=255,
                    )
                    ssim_list.append(ssim)
    finally:
        torch.backends.cudnn.benchmark = previous_benchmark
    return np.mean(ssim_list) if ssim_list else 0.0


# ==================== 主训练 ====================
def main():
    from utils.datasets import RestorationDataset
    from utils.data_utils import build_pairs_by_level

    import argparse
    _ap = argparse.ArgumentParser(description="训练自适应复原网络 U-Net-ABE（4 级版本）")
    _ap.add_argument("--task", default="overexposure", choices=["blur", "overexposure"])
    _ap.add_argument("--level", type=int, default=3, choices=[2, 3, 4, 5])
    _ap.add_argument("--epochs", type=int, default=50)
    _ap.add_argument("--full-depth-weight", type=float, default=0.3,
                     help="全深度监督项权重，0 表示关闭（默认 0.3）")
    _ap.add_argument("--full-depth-every", type=int, default=4,
                     help="每多少个 iteration 补一次全深度前向（默认 4）")
    # ===== 损失函数消融用（正常训练不要加这些参数）=====
    _ap.add_argument("--tag", default="",
                     help="消融标签：权重会存到 outputs/checkpoints/restoration/_ablation/<tag>/ 下")
    _ap.add_argument("--no-freq", action="store_true", help="关闭复数频谱L1损失")
    _ap.add_argument("--no-ssim", action="store_true", help="关闭SSIM损失")
    _ap.add_argument("--fixed-weights", action="store_true",
                     help="三项损失权重固定为初值，不参与学习")
    _ap.add_argument("--val-every", type=int, default=3,
                     help="每多少个 epoch 做一次自适应验证并更新最优模型（默认 3）")
    _ap.add_argument("--val-from", type=int, default=30,
                     help="从第几个 epoch 才开始验证（默认 30，跳过热身阶段）")
    _ap.add_argument("--full-val-every", type=int, default=0,
                     help="每多少个 epoch 做一次全深度验证；0=关闭（默认关闭，它只用于提示）")
    _ap.add_argument("--seed", type=int, default=42,
                     help="随机种子，控制权重初始化、数据打乱与数据增强（默认 42）")
    _ap.add_argument("--batch-size", type=int, default=8,
                     help="训练批量大小（默认 8，与本文正式模型一致）")
    _ap.add_argument("--num-workers", type=int, default=4,
                     help="DataLoader worker 数，只影响速度（默认 4）")
    _ap.add_argument(
        "--exit-mode",
        default="threshold",
        choices=["early", "threshold"],
        help="固定层级早退或固定层级加收益阈值继续（默认 threshold）",
    )
    _ap.add_argument(
        "--benefit-threshold",
        type=float,
        default=0.05,
        help="预测相对MSE降幅阈值，单位10个百分点；0.05表示0.5%%",
    )
    _ap.add_argument(
        "--benefit-loss-weight",
        type=float,
        default=0.02,
        help="块级深层收益预测器的辅助损失权重（默认 0.02）",
    )
    _ap.add_argument(
        "--depth-blend-radius",
        type=int,
        default=4,
        help="深度块边界的平滑半径，单位为像素；0 表示硬拼接",
    )
    _args = _ap.parse_args()
    TASK = _args.task
    LEVEL = _args.level
    TRAIN_MODE = "masked"      # 训练走整图掩码路径（快、可求导）
    VAL_MODE = _args.exit_mode
    # 全深度监督：掩码路径下已退出的块不会把梯度传回深层子解码器，
    # 对"几乎没有深度4块"的任务（如 blur/level_2）最深层等于没被训练。
    # 这里周期性补一路全深度前向，让所有解码器都能拿到梯度。
    FULL_DEPTH_WEIGHT = _args.full_depth_weight
    FULL_DEPTH_EVERY = max(1, _args.full_depth_every)
    ensure_output_dirs()
    DATA_ROOT = DISTORTED_ROOT
    MODEL_SAVE_DIR = CHECKPOINT_ROOT / "restoration"
    # 块级等级由 DenseNet PDLA（train_pdla.py）提供，网络内已无块级分类头

    BATCH_SIZE = max(1, _args.batch_size)
    EPOCHS = _args.epochs
    IMG_SIZE = 256
    LEARNING_RATE = 1e-3
    WEIGHT_DECAY = 1e-4
    NUM_WORKERS = max(0, _args.num_workers)
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    WARMUP_EPOCHS = 30
    LEARNABLE_WEIGHTS = not _args.fixed_weights
    USE_FREQ = not _args.no_freq
    USE_SSIM = not _args.no_ssim
    VAL_EVERY = max(1, _args.val_every)
    FULL_VAL_EVERY = max(0, _args.full_val_every)     # 0 = 关闭全深度验证
    VAL_FROM = max(1, _args.val_from)
    SEED = int(_args.seed)
    # 固定随机性：不设种子的话，权重初始化、DataLoader 的打乱顺序、
    # RandomHorizontalFlip / RandomBlur 每次都不一样，同一配置跑两遍
    # 结果能差 0.2~0.3 dB，消融实验就没法比。
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    LOSS_LR_SCALE = 0.1          # 损失权重学习率 = 模型学习率 × 0.1
    REG_LAMBDA = 0.01            # 权重正则化强度
    BENEFIT_THRESHOLD = float(_args.benefit_threshold)
    BENEFIT_LOSS_WEIGHT = max(0.0, float(_args.benefit_loss_weight))
    DEPTH_BLEND_RADIUS = max(0, int(_args.depth_blend_radius))

    print(f"\n===== HybridAdaptiveNet (FEM + 自适应退出 + 动态权重) : {TASK} level_{LEVEL} =====")
    print(f"可学习损失权重: {LEARNABLE_WEIGHTS}")
    if _args.tag or not (USE_FREQ and USE_SSIM):
        print(f"消融标签: {_args.tag or '(无)'} | 频域L1: {USE_FREQ} | SSIM: {USE_SSIM}")
    print(f"验证设置: 第 {VAL_FROM} 轮起每 {VAL_EVERY} 轮验证一次；"
          f"全深度验证 {'关闭' if FULL_VAL_EVERY == 0 else '每 %d 轮' % FULL_VAL_EVERY}")
    print(f"随机种子: {SEED}")
    print(f"批量大小: {BATCH_SIZE} | DataLoader workers: {NUM_WORKERS}")
    print(
        f"退出策略: {VAL_MODE} | 固定层级下界 + 深层收益阈值 "
        f"{BENEFIT_THRESHOLD:.3f} (= {BENEFIT_THRESHOLD * 10:.2f}% MSE降幅) | "
        f"收益头损失权重 {BENEFIT_LOSS_WEIGHT}"
    )
    print(f"深度块边界平滑半径: {DEPTH_BLEND_RADIUS} 像素")
    print("全深度监督: " + ("关闭" if FULL_DEPTH_WEIGHT <= 0
                             else f"每 {FULL_DEPTH_EVERY} 个 iteration 补一次，权重 {FULL_DEPTH_WEIGHT}"))
    print(f"损失权重学习率 = {LEARNING_RATE * LOSS_LR_SCALE}")
    print(f"使用设备: {DEVICE}")

    train_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        RandomBlur(kernel_size=5, sigma=(0.5, 1.5)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
    ])
    val_test_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
    ])

    distorted_dir = DATA_ROOT / TASK
    train_pairs, val_pairs, _ = build_pairs_by_level(distorted_dir, CLEAN_ROOT, DATA_ROOT, LEVEL)

    train_dataset = RestorationDataset(train_pairs, transform=train_transform, task=TASK, split="train",
                                       return_patch_labels=True)
    val_dataset = RestorationDataset(val_pairs, transform=val_test_transform, task=TASK, split="val",
                                     return_patch_labels=True)

    _gen = torch.Generator()
    _gen.manual_seed(SEED)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,
                              generator=_gen,
                              num_workers=NUM_WORKERS, pin_memory=True, persistent_workers=True, prefetch_factor=2)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False,
                            num_workers=NUM_WORKERS, pin_memory=True, persistent_workers=True, prefetch_factor=2)

    model = HybridAdaptiveNet(num_classes=4, cond_dim=32).to(DEVICE)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"参数量: {total_params / 1e6:.2f}M")

    # （原“加载 classifier.pth 并冻结分类头”的分支已删除：等级改由 PDLA 提供）

    # ===== 损失函数（动态权重） =====
    # 三项初值统一为 1.0：实测三项损失的数值量级基本相同
    # （L1≈0.0061、频域L1≈0.0071、SSIM≈0.0067），标称权重即实际贡献比例。
    # 若沿用旧值 (1.0, 0.01, 0.05)，频域项只占总损失约 1%，等于没启用。
    INIT_W_L1 = 1.0
    INIT_W_FREQ = 1.0
    INIT_W_SSIM = 1.0
    criterion = CombinedLoss(
        init_l1=INIT_W_L1, init_freq=INIT_W_FREQ, init_ssim=INIT_W_SSIM,
        learnable=LEARNABLE_WEIGHTS,
        reg_lambda=REG_LAMBDA,
        use_freq=USE_FREQ,
        use_ssim=USE_SSIM,
    )
    print(f"损失初值: w_l1={INIT_W_L1}  w_freq={INIT_W_FREQ}  w_ssim={INIT_W_SSIM}")

    # ===== 优化器：模型参数 + 损失权重参数 =====
    model_params = [p for p in model.parameters() if p.requires_grad]
    if LEARNABLE_WEIGHTS:
        loss_params = [criterion.log_w_l1, criterion.log_w_freq, criterion.log_w_ssim]
        optimizer = optim.AdamW([
            {'params': model_params, 'lr': LEARNING_RATE, 'weight_decay': WEIGHT_DECAY},
            {'params': loss_params, 'lr': LEARNING_RATE * LOSS_LR_SCALE, 'weight_decay': 0.0}
        ])
        print(f"损失权重参数: log_w_l1, log_w_freq, log_w_ssim")
    else:
        optimizer = optim.AdamW(model_params, lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

    def lambda_lr(epoch):
        if epoch < 10:
            return (epoch + 1) / 10
        else:
            progress = (epoch - 10) / (EPOCHS - 10)
            return 0.5 * (1 + np.cos(progress * np.pi))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda_lr)

    scaler = torch.amp.GradScaler('cuda')

    best_val_ssim = 0.0
    if _args.tag:
        save_dir = MODEL_SAVE_DIR / "_ablation" / _args.tag / TASK / f"level_{LEVEL}"
    else:
        save_dir = MODEL_SAVE_DIR / TASK / f"level_{LEVEL}"
    save_dir.mkdir(parents=True, exist_ok=True)
    best_model_path = save_dir / "restoration_unet.pth"

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0
        full_loss_sum = 0.0
        full_loss_cnt = 0
        benefit_loss_sum = 0.0
        benefit_loss_cnt = 0
        pbar = tqdm(
            train_loader,
            desc=f"Epoch {epoch}",
            mininterval=15.0,
            maxinterval=30.0,
        )

        if epoch <= WARMUP_EPOCHS:
            use_gt = True
        else:
            use_gt = random.random() < 0.5

        for step, batch in enumerate(pbar, 1):
            dist = batch[0].to(DEVICE, non_blocking=True)
            clean = batch[1].to(DEVICE, non_blocking=True)
            patch_labels = batch[3].to(DEVICE, non_blocking=True) - 1

            if patch_labels.dim() == 4:
                patch_labels = patch_labels.squeeze(1)
            if patch_labels.shape[1:] != (8, 8):
                patch_labels = F.interpolate(patch_labels.float().unsqueeze(1),
                                              size=(8, 8), mode='nearest').squeeze(1)
            patch_labels = patch_labels.long()

            optimizer.zero_grad()

            # ---- 周期性补一路全深度监督 ----
            # 掩码路径里 x = where(mask, x, x_new)，已退出的块不会把梯度传到
            # 深层子解码器的卷积上；blur/level_2 这种"深度4块≈0%"的任务，
            # dec1 就等于随机初始化，强行全深度推理会输出饱和残差。
            # 全深度前向单独反传，既让所有解码器拿到梯度，也避免两套计算图
            # 同时驻留显存（峰值显存不变）。
            do_full = FULL_DEPTH_WEIGHT > 0 and (step % FULL_DEPTH_EVERY == 0)
            loss_full = None
            if do_full:
                with torch.amp.autocast('cuda'):
                    outputs_full, _, final_full = model(
                        dist, force_full_depth=True,
                        target_levels=None, use_gt_for_exit=False,
                        depth_blend_radius=DEPTH_BLEND_RADIUS,
                    )
                    l1_full = nn.L1Loss()(final_full, clean)
                    loss_full = l1_full if outputs_full is None else \
                        criterion(outputs_full, clean) + l1_full
                scaler.scale(FULL_DEPTH_WEIGHT * loss_full).backward()

            with torch.amp.autocast('cuda'):
                outputs, _, final, aux = model(
                    dist, force_full_depth=False, mode=TRAIN_MODE,
                    target_levels=patch_labels, return_aux=True,
                    depth_blend_radius=DEPTH_BLEND_RADIUS,
                )

                loss_final = nn.L1Loss()(final, clean)
                if outputs is None:          # 早退路径只返回最终输出
                    loss = loss_final
                    benefit_loss = final.new_zeros(())
                else:
                    loss = criterion(outputs, clean) + loss_final
                    benefit_loss = model.benefit_loss(aux, outputs, clean)
                    if BENEFIT_LOSS_WEIGHT > 0:
                        loss = loss + BENEFIT_LOSS_WEIGHT * benefit_loss

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item() * dist.size(0)
            if loss_full is not None:
                full_loss_sum += loss_full.item()
                full_loss_cnt += 1
            if outputs is not None:
                benefit_loss_sum += benefit_loss.item()
                benefit_loss_cnt += 1
            pbar.set_postfix(
                loss=loss.item(),
                full=("\u2014" if loss_full is None else f"{loss_full.item():.4f}"),
                benefit=f"{benefit_loss.item():.4f}",
                w_l1=criterion.w_l1.item(),
                w_fr=criterion.w_freq.item(),
                w_ss=criterion.w_ssim.item()
            )

        avg_loss = total_loss / len(train_loader.dataset)
        scheduler.step()

        # ===== 验证降频 =====
        # 原来每个 epoch 都要跑两遍完整验证（自适应 + 全深度），其中全深度那遍
        # 只用来打印一句提示，却占了近 1/3 的 epoch 时间。这里降到：
        #   自适应验证：每 VAL_EVERY 轮一次（第 1 轮和最后一轮必做）
        #   全深度验证：每 FULL_VAL_EVERY 轮一次
        # 前 VAL_FROM 轮是热身（块级标签用真值），模型没定型，验证基本是白跑；
        # 最后一轮无论如何都要验证一次，否则可能一个权重都存不下来。
        do_val = ((epoch >= VAL_FROM) and (epoch % VAL_EVERY == 0)) or (epoch == EPOCHS)
        val_ssim_adapt = best_val_ssim
        val_ssim_full = float("nan")
        if do_val:
            print(f"  [验证] 第 {epoch}/{EPOCHS} 轮，{len(val_dataset)} 张（自适应退出）...")
            val_ssim_adapt = compute_ssim(model, val_loader, DEVICE,
                                          force_full_depth=False, mode=VAL_MODE,
                                          desc=f"验证(自适应) {epoch}/{EPOCHS}",
                                          benefit_threshold=BENEFIT_THRESHOLD,
                                          depth_blend_radius=DEPTH_BLEND_RADIUS)
            if FULL_VAL_EVERY > 0 and ((epoch % FULL_VAL_EVERY == 0) or (epoch == EPOCHS)):
                print(f"  [验证] 第 {epoch}/{EPOCHS} 轮（全深度）...")
                val_ssim_full = compute_ssim(model, val_loader, DEVICE,
                                             force_full_depth=True, mode="full",
                                             desc=f"验证(全深度) {epoch}/{EPOCHS}")

        # 打印权重
        w_l1 = criterion.w_l1.item()
        w_freq = criterion.w_freq.item()
        w_ssim = criterion.w_ssim.item()
        full_msg = (f", FullLoss={full_loss_sum / full_loss_cnt:.6f}"
                    if full_loss_cnt else "")
        benefit_msg = (
            f", BenefitLoss={benefit_loss_sum / benefit_loss_cnt:.6f}"
            if benefit_loss_cnt else ""
        )
        if (do_val and FULL_DEPTH_WEIGHT > 0 and val_ssim_full == val_ssim_full
                and val_ssim_full < val_ssim_adapt - 0.03):
            print(f"  提示：ValSSIM(全深度) 比自适应低 "
                  f"{val_ssim_adapt - val_ssim_full:.4f}，深层解码器可能仍训练不足，"
                  f"可调大 --full-depth-weight 或调小 --full-depth-every")

        if do_val:
            full_txt = ("%.4f" % val_ssim_full) if val_ssim_full == val_ssim_full else "—"
            val_msg = f"ValSSIM(ad)={val_ssim_adapt:.4f}, ValSSIM(full)={full_txt}"
        else:
            val_msg = "本轮跳过验证"
        print(f"Epoch {epoch:3d}: Loss={avg_loss:.6f}, "
              f"w_l1={w_l1:.4f}, w_freq={w_freq:.4f}, w_ssim={w_ssim:.4f}, "
              f"{val_msg}{full_msg}{benefit_msg}")

        if do_val and val_ssim_adapt > best_val_ssim:
            best_val_ssim = val_ssim_adapt
            # 保存模型 + 损失权重
            save_dict = {
                'model': model.state_dict(),
                'log_w_l1': criterion.log_w_l1.detach().cpu() if LEARNABLE_WEIGHTS else None,
                'log_w_freq': criterion.log_w_freq.detach().cpu() if LEARNABLE_WEIGHTS else None,
                'log_w_ssim': criterion.log_w_ssim.detach().cpu() if LEARNABLE_WEIGHTS else None,
                'exit_protocol': VAL_MODE,
                'benefit_threshold': BENEFIT_THRESHOLD,
                'benefit_loss_weight': BENEFIT_LOSS_WEIGHT,
                'frequency_loss': 'complex_spectrum_l1',
            }
            torch.save(save_dict, best_model_path)
            print(f"  保存最佳模型，Val SSIM(自适应)={best_val_ssim:.4f}")

        if epoch % 10 == 0:
            gc.collect()
            torch.cuda.empty_cache()

    print(f"\n训练完成！最佳验证 SSIM (自适应退出): {best_val_ssim:.4f}")
    print(f"最终权重: w_l1={criterion.w_l1.item():.4f}, "
          f"w_freq={criterion.w_freq.item():.4f}, "
          f"w_ssim={criterion.w_ssim.item():.4f}")


if __name__ == "__main__":
    main()
