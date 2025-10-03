import torch
import torch.nn as nn
import torch.nn.functional as F


class SSIM(nn.Module):
    def __init__(self, window_size: int = 11, channel: int = 3):
        super().__init__()
        self.window_size = window_size
        self.channel = channel
        self.register_buffer('window', self._create_window(window_size, channel))

    def _gaussian(self, window_size: int, sigma: float) -> torch.Tensor:
        gauss = torch.tensor([math.exp(-(x - window_size // 2) ** 2 / float(2 * sigma ** 2)) for x in range(window_size)])
        return gauss / gauss.sum()

    def _create_window(self, window_size: int, channel: int) -> torch.Tensor:
        import math as _math
        _1d = torch.tensor([_math.exp(-(x - window_size // 2) ** 2 / float(2 * 1.5 ** 2)) for x in range(window_size)])
        _1d = (_1d / _1d.sum()).unsqueeze(1)
        _2d = _1d @ _1d.t()
        window = _2d.expand(channel, 1, window_size, window_size).contiguous()
        return window

    def forward(self, img1: torch.Tensor, img2: torch.Tensor) -> torch.Tensor:
        C1 = 0.01 ** 2
        C2 = 0.03 ** 2
        # 确保窗口权重与输入张量在同一设备上
        window = self.window.to(img1.device)
        mu1 = F.conv2d(img1, window, padding=self.window_size // 2, groups=self.channel)
        mu2 = F.conv2d(img2, window, padding=self.window_size // 2, groups=self.channel)
        mu1_sq = mu1.pow(2)
        mu2_sq = mu2.pow(2)
        mu1_mu2 = mu1 * mu2
        sigma1_sq = F.conv2d(img1 * img1, window, padding=self.window_size // 2, groups=self.channel) - mu1_sq
        sigma2_sq = F.conv2d(img2 * img2, window, padding=self.window_size // 2, groups=self.channel) - mu2_sq
        sigma12 = F.conv2d(img1 * img2, window, padding=self.window_size // 2, groups=self.channel) - mu1_mu2
        ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
        return ssim_map.mean()


class L1SSIMLoss(nn.Module):
    def __init__(self, alpha: float = 0.84):
        super().__init__()
        self.alpha = alpha
        self.l1 = nn.L1Loss()
        self.ssim = SSIM(window_size=11, channel=3)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        l1 = self.l1(pred, target)
        ssim = self.ssim(pred, target)
        return (1 - self.alpha) * l1 + self.alpha * (1 - ssim)


class L1SSIMLPIPSLoss(nn.Module):
    def __init__(self, alpha: float = 0.84, lpips_weight: float = 0.15, net: str = 'vgg'):
        super().__init__()
        self.alpha = alpha
        self.l1 = nn.L1Loss()
        self.ssim = SSIM(window_size=11, channel=3)
        try:
            import lpips as _lpips
            self.lpips = _lpips.LPIPS(net=net)
            self.use_lpips = True
        except Exception:
            self.use_lpips = False
            self.lpips = None
        self.lpips_weight = lpips_weight

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        l1 = self.l1(pred, target)
        ssim = self.ssim(pred, target)
        loss = (1 - self.alpha) * l1 + self.alpha * (1 - ssim)
        if self.use_lpips:
            # LPIPS expects inputs in [-1,1]
            loss = loss + self.lpips_weight * self.lpips(pred, target).mean()
        return loss


