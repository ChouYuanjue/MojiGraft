import os
import math
import json
from typing import Dict, Any

import torch
from torch.utils.data import DataLoader
from torchvision.utils import save_image
from losses import L1SSIMLoss
from tqdm import tqdm

from emoji_dataset import EmojiFusionDataset
from models.unet import UNet
from models.unet_se import SEUNet
from models.unet_positional import PositionalUNet
from metrics import eval_batch_metrics


def set_seed(seed: int = 42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


class ExponentialMovingAverage:
    def __init__(self, model: torch.nn.Module, decay: float = 0.999):
        self.decay = decay
        self.shadow: Dict[str, torch.Tensor] = {}
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()

    @torch.no_grad()
    def update(self, model: torch.nn.Module):
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            assert name in self.shadow
            new_average = (1.0 - self.decay) * param.data + self.decay * self.shadow[name]
            self.shadow[name] = new_average.clone()

    @torch.no_grad()
    def apply_to(self, model: torch.nn.Module):
        for name, param in model.named_parameters():
            if name in self.shadow:
                param.data.copy_(self.shadow[name])


class LimitedDataset:
    def __init__(self, dataset, max_samples=1000):
        self.dataset = dataset
        self.max_samples = min(max_samples, len(dataset))
        
    def __len__(self):
        return self.max_samples
        
    def __getitem__(self, idx):
        if idx >= self.max_samples:
            raise IndexError("Dataset index out of range")
        return self.dataset[idx]


def evaluate(model: torch.nn.Module, loader: DataLoader, device: torch.device, max_batches: int = 50) -> Dict[str, Any]:
    model.eval()
    l1 = torch.nn.L1Loss()
    total_l1 = 0.0
    num = 0
    with torch.no_grad():
        for i, batch in enumerate(loader):
            inputs = batch['input'].to(device)
            target = batch['target'].to(device)
            pred = model(inputs)
            loss_l1 = l1(pred, target)
            total_l1 += loss_l1.item()
            num += 1
            if i + 1 >= max_batches:
                break
    model.train()
    return {"val_l1": total_l1 / max(1, num)}


def main():
    set_seed(42)

    train_json = os.path.join("dataset", "processed", "train_data.json")
    val_json = os.path.join("dataset", "processed", "val_data.json")
    emoji_dir = os.path.join("dataset", "emoji_images")
    fusion_dir = os.path.join("dataset", "fusion_images")

    assert os.path.isfile(train_json), "缺少 dataset/processed/train_data.json, 请先运行 prepare_dataset.py"
    assert os.path.isfile(val_json), "缺少 dataset/processed/val_data.json, 请先运行 prepare_dataset.py"

    # 创建数据集并限制训练数据为1000个样本
    train_ds_full = EmojiFusionDataset(train_json, emoji_dir, fusion_dir, training=True)
    train_ds = LimitedDataset(train_ds_full, max_samples=1000)
    val_ds = EmojiFusionDataset(val_json, emoji_dir, fusion_dir)

    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    
    if use_cuda:
        print("检测到CUDA，使用GPU加速训练")
    else:
        print("CUDA不可用，使用CPU训练（速度较慢）")
    
    # 小规模数据减小batch_size
    batch_size = 8
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=use_cuda)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=use_cuda)

    model_name = os.environ.get("MODEL", "positional_unet").lower()
    if model_name == "seunet":
        model = SEUNet(in_channels=6, out_channels=3, base_channels=64).to(device)
        out_dir = os.path.join("outputs", "unet_test_se")
    elif model_name == "unet":
        model = UNet(in_channels=6, out_channels=3, base_channels=64).to(device)
        out_dir = os.path.join("outputs", "unet_test_basic")
    else: 
        model = PositionalUNet(in_channels=6, out_channels=3, base_channels=64).to(device)
        out_dir = os.path.join("outputs", "unet_test_positional")

    # 对于位置感知模型使用更小的学习率
    learning_rate = 5e-5 if model_name == "positional_unet" else 1e-4
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda") if use_cuda else None
    ema = ExponentialMovingAverage(model, decay=0.999)
    criterion = L1SSIMLoss(alpha=0.84)

    os.makedirs(out_dir, exist_ok=True)

    epochs = 50
    log: Dict[str, Any] = {"train": [], "val": []}

    global_step = 0
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
  
    best_val_loss = float('inf')
    patience = 15
    counter = 0
    
    print(f"开始训练 {model_name} 模型，使用 {epochs} 个epoch，数据集大小：{len(train_ds)}个样本")
    
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}", ncols=100)
        for batch in pbar:
            inputs = batch['input'].to(device, non_blocking=True)
            target = batch['target'].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            device_type = "cuda" if use_cuda else "cpu"
            with torch.amp.autocast(device_type=device_type, enabled=use_cuda):
                pred = model(inputs)
                loss = criterion(pred, target)

            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

            ema.update(model)
            running_loss += loss.item()
            global_step += 1
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        avg_train = running_loss / max(1, len(train_loader))

        val_metrics = evaluate(model, val_loader, device)

        if val_metrics['val_l1'] < best_val_loss:
            best_val_loss = val_metrics['val_l1']
            counter = 0
            ckpt = {
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "ema": ema.shadow,
            }
            torch.save(ckpt, os.path.join(out_dir, 'best_model.pt'))
        else:
            counter += 1
            if counter >= patience:
                print("早停触发")
                break
        
        # 根据模型类型创建相应的EMA模型
        if model_name == "seunet":
            ema_model = SEUNet(in_channels=6, out_channels=3, base_channels=64).to(device)
        elif model_name == "unet":
            ema_model = UNet(in_channels=6, out_channels=3, base_channels=64).to(device)
        else:
            ema_model = PositionalUNet(in_channels=6, out_channels=3, base_channels=64).to(device)
            
        ema_model.load_state_dict(model.state_dict())
        ema.apply_to(ema_model)
        ema_val_metrics = evaluate(ema_model, val_loader, device)

        log_entry = {
            "epoch": epoch,
            "train_l1": avg_train,
            "val_l1": val_metrics["val_l1"],
            "ema_val_l1": ema_val_metrics["val_l1"],
        }
        log["train"].append(log_entry)
        print(json.dumps(log_entry, ensure_ascii=False))

        ckpt = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "ema": ema.shadow,
        }
        torch.save(ckpt, os.path.join(out_dir, f"epoch_{epoch}.pt"))

        model.eval()
        with torch.no_grad():
            batch = next(iter(val_loader))
            inputs = batch['input'].to(device)
            target = batch['target'].to(device)
            pred = model(inputs)
            m = eval_batch_metrics(pred, target)
            log_entry.update({"psnr": m["psnr"], "ssim": m["ssim"]})
            grid = torch.cat([inputs[:, :3], inputs[:, 3:6], pred, target], dim=0)
            save_image((grid * 0.5 + 0.5).clamp(0, 1), os.path.join(out_dir, f"samples_epoch_{epoch}.png"), nrow=inputs.size(0))

    with open(os.path.join(out_dir, "training_log.json"), "w") as f:
        json.dump(log, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()