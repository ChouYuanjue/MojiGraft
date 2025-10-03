import os
import json
import torch
from PIL import Image
from torchvision import transforms
from models.unet import UNet
from models.unet_se import SEUNet
from models.unet_positional import PositionalUNet 


def load_image_rgb(path: str, size: int = 256) -> torch.Tensor:
    img = Image.open(path)
    if img.mode in ('P', 'LA', 'RGBA'):
        img = img.convert('RGBA')
        bg = Image.new('RGBA', img.size, (255, 255, 255, 255))
        bg.paste(img, (0, 0), img)
        img = bg.convert('RGB')
    else:
        img = img.convert('RGB')
    tfm = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    ])
    return tfm(img)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--emoji1', required=True)
    parser.add_argument('--emoji2', required=True)
    parser.add_argument('--ckpt', required=True)
    parser.add_argument('--out', default='output.png')
    parser.add_argument('--model', default='seunet', choices=['unet', 'seunet', 'positional_unet'])  # 添加positional_unet选项
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    if args.model == 'seunet':
        model = SEUNet(6, 3, 64)
    elif args.model == 'positional_unet':
        model = PositionalUNet(6, 3, 64)
    else:
        model = UNet(6, 3, 64)
    ckpt = torch.load(args.ckpt, map_location='cpu')
    model.load_state_dict(ckpt['model'])
    model.to(device).eval()

    e1 = load_image_rgb(args.emoji1)
    e2 = load_image_rgb(args.emoji2)
    x = torch.cat([e1, e2], dim=0).unsqueeze(0).to(device)

    with torch.no_grad():
        y = model(x)
    y = (y.squeeze(0).cpu() * 0.5 + 0.5).clamp(0, 1)
    from torchvision.utils import save_image
    save_image(y, args.out)
    print(f'saved to {args.out}')


if __name__ == '__main__':
    main()


