import torch
import torch.nn.functional as F
from typing import Dict
from losses import SSIM as _SSIM


def psnr(pred: torch.Tensor, target: torch.Tensor, max_val: float = 1.0) -> float:
    mse = F.mse_loss(pred, target, reduction='mean').item()
    if mse == 0:
        return 99.0
    import math
    return 20.0 * math.log10(max_val) - 10.0 * math.log10(mse)


@torch.no_grad()
def eval_batch_metrics(pred: torch.Tensor, target: torch.Tensor) -> Dict[str, float]:
    pred_clamped = pred.clamp(-1, 1)
    target_clamped = target.clamp(-1, 1)
    pred01 = (pred_clamped + 1) / 2
    target01 = (target_clamped + 1) / 2
    ssim_val = _SSIM(window_size=11, channel=3)(pred01, target01).item()
    psnr_val = psnr(pred01, target01, max_val=1.0)
    return {"psnr": psnr_val, "ssim": ssim_val}


