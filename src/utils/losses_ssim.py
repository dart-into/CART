import torch
import torch.nn as nn
import torch.fft as fft
import torchvision.models as models
from kornia.losses import SSIMLoss
from kornia.filters import sobel

class FrequencyL1Loss(nn.Module):
    def __init__(self, eps=1e-8):
        super().__init__()
        self.eps = eps
    def forward(self, pred, target):
        pred_fft = fft.rfft2(pred, norm='ortho')
        target_fft = fft.rfft2(target, norm='ortho')
        pred_mag = torch.abs(pred_fft) + self.eps
        target_mag = torch.abs(target_fft) + self.eps
        return nn.functional.l1_loss(pred_mag, target_mag)

class PerceptualLoss(nn.Module):
    def __init__(self, layers=[3,8,15], weights=[1.0,1.0,1.0]):
        super().__init__()
        vgg = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1).features.eval()
        for p in vgg.parameters():
            p.requires_grad = False
        self.vgg = vgg
        self.layers = layers
        self.weights = weights
        self.criterion = nn.L1Loss()
        self.register_buffer('mean', torch.tensor([0.485,0.456,0.406]).view(1,3,1,1))
        self.register_buffer('std', torch.tensor([0.229,0.224,0.225]).view(1,3,1,1))
        self._device_set = False
    def to_device(self, device):
        if not self._device_set:
            self.vgg = self.vgg.to(device)
            self.mean = self.mean.to(device)
            self.std = self.std.to(device)
            self._device_set = True
    def forward(self, pred, target):
        device = pred.device
        self.to_device(device)
        pred_norm = (pred - self.mean) / self.std
        target_norm = (target - self.mean) / self.std
        pred_features = []
        target_features = []
        x = pred_norm
        y = target_norm
        for i, layer in enumerate(self.vgg):
            x = layer(x)
            y = layer(y)
            if i in self.layers:
                pred_features.append(x)
                target_features.append(y)
        loss = 0
        for p, t, w in zip(pred_features, target_features, self.weights):
            loss += w * self.criterion(p, t)
        return loss

class EdgeLoss(nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, pred, target):
        pred_edge = sobel(pred)
        target_edge = sobel(target)
        return nn.functional.l1_loss(pred_edge, target_edge)

class RestorationLoss(nn.Module):
    def __init__(self, freq_weight=0.01, perceptual_weight=0.1, ssim_weight=0.2, edge_weight=0.05):
        super().__init__()
        self.l1 = nn.L1Loss()
        self.freq_l1 = FrequencyL1Loss()
        self.perceptual = PerceptualLoss()
        self.ssim = SSIMLoss(window_size=11, reduction='mean')
        self.edge = EdgeLoss()
        self.freq_weight = freq_weight
        self.perceptual_weight = perceptual_weight
        self.ssim_weight = ssim_weight
        self.edge_weight = edge_weight

    def forward(self, pred_list, target):
        total = 0.0
        for pred in pred_list:
            if pred.shape[2:] != target.shape[2:]:
                pred = nn.functional.interpolate(pred, size=target.shape[2:], mode='bilinear')
            l1_loss = self.l1(pred, target)
            freq_loss = self.freq_weight * self.freq_l1(pred, target)
            perc_loss = self.perceptual_weight * self.perceptual(pred, target)
            ssim_loss = self.ssim_weight * (1 - self.ssim(pred, target))
            edge_loss = self.edge_weight * self.edge(pred, target)
            total += l1_loss + freq_loss + perc_loss + ssim_loss + edge_loss
        return total / len(pred_list)