import os
import torch
from PIL import Image, ImageFont
from pilmoji import Pilmoji
from torchvision import transforms
from models.unet import UNet
from models.unet_se import SEUNet
import tempfile


def emoji_to_filename(emoji: str) -> str:
    codes = ["u{:x}".format(ord(ch)) for ch in emoji]
    return "_".join(codes) + ".png"


def render_emoji_to_temp(emoji: str, size: int = 256) -> str:
    font_path = os.path.join("resources", "NotoColorEmoji-Regular.ttf")
    if not os.path.exists(font_path):
        raise FileNotFoundError(f"字体文件不存在: {font_path}")

    temp_file = tempfile.NamedTemporaryFile(suffix='.png', delete=False)
    temp_path = temp_file.name
    temp_file.close()
    
    try:
        img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
        font = ImageFont.truetype(font_path, int(size * 0.8))
        
        with Pilmoji(img) as pilmoji:
            pilmoji.text((0, 0), emoji, font=font)

        bbox = img.getbbox()
        if bbox:
            cropped = img.crop(bbox)
            final_img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
            offset_x = (size - cropped.width) // 2
            offset_y = (size - cropped.height) // 2
            final_img.paste(cropped, (offset_x, offset_y), cropped)
        else:
            final_img = img

        rgb_img = Image.new("RGB", (size, size), (255, 255, 255))
        rgb_img.paste(final_img, (0, 0), final_img)
        rgb_img.save(temp_path)
        
        return temp_path
    except Exception as e:
        os.unlink(temp_path)
        raise e


def load_model(checkpoint_path: str, model_type: str = "seunet"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    if model_type.lower() == "seunet":
        model = SEUNet(in_channels=6, out_channels=3, base_channels=64)
    else:
        model = UNet(in_channels=6, out_channels=3, base_channels=64)
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model'])
    model.to(device).eval()
    
    return model, device


def preprocess_image(image_path: str) -> torch.Tensor:
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    
    img = Image.open(image_path).convert('RGB')
    return transform(img)


def fuse_emojis(model, device, emoji1_path: str, emoji2_path: str) -> Image.Image:
    img1 = preprocess_image(emoji1_path).unsqueeze(0).to(device)
    img2 = preprocess_image(emoji2_path).unsqueeze(0).to(device)
    
    input_tensor = torch.cat([img1, img2], dim=1)

    with torch.no_grad():
        output = model(input_tensor)

    output = output.squeeze(0).cpu()
    output = (output * 0.5 + 0.5).clamp(0, 1)

    output_np = output.permute(1, 2, 0).numpy()
    output_img = Image.fromarray((output_np * 255).astype('uint8'))
    
    return output_img


def main():
    print("Emoji融合演示")
    print("=" * 50)
    
    model_dir = "outputs/unet"
    if not os.path.exists(model_dir):
        print(f"模型目录不存在: {model_dir}")
        print("请先运行训练脚本生成模型")
        return
 
    checkpoints = [f for f in os.listdir(model_dir) if f.startswith("epoch_") and f.endswith(".pt")]
    if not checkpoints:
        print(f"在 {model_dir} 中未找到训练好的模型")
        return
    
    latest_checkpoint = sorted(checkpoints, key=lambda x: int(x.split('_')[1].split('.')[0]))[-1]
    checkpoint_path = os.path.join(model_dir, latest_checkpoint)
    
    print(f"使用模型: {latest_checkpoint}")
    
    # 加载模型
    try:
        model, device = load_model(checkpoint_path, "seunet")
        print(f"模型加载成功 (设备: {device})")
    except Exception as e:
        print(f"模型加载失败: {e}")
        return
    
    # 检查字体
    font_path = os.path.join("resources", "NotoColorEmoji-Regular.ttf")
    if not os.path.exists(font_path):
        print(f"字体文件不存在: {font_path}")
        print("请下载 NotoColorEmoji-Regular.ttf 并放到 resources/ 目录")
        return
    
    print("\n使用方法:")
    print("1. 输入两个emoji字符")
    print("2. 模型将生成融合结果")
    print("3. 输入 'quit' 退出")
    print("-" * 50)
    
    while True:
        try:
            # 获取用户输入
            emoji1 = input("\n请输入第一个emoji: ").strip()
            if emoji1.lower() == 'quit':
                break
            
            emoji2 = input("请输入第二个emoji: ").strip()
            if emoji2.lower() == 'quit':
                break
            
            if not emoji1 or not emoji2:
                print("请输入有效的emoji字符")
                continue
            
            print(f"\n正在融合: {emoji1} + {emoji2}")
            
            # 渲染emoji为临时文件
            temp1 = render_emoji_to_temp(emoji1)
            temp2 = render_emoji_to_temp(emoji2)
            
            try:
                # 生成融合结果
                result = fuse_emojis(model, device, temp1, temp2)
                
                # 保存结果
                output_filename = f"fusion_{emoji1}_{emoji2}.png"
                result.save(output_filename)
                
                print(f"融合完成! 结果保存为: {output_filename}")
                
                # 显示结果
                result.show()
                
            finally:
                # 清理临时文件
                os.unlink(temp1)
                os.unlink(temp2)
                
        except KeyboardInterrupt:
            print("\n融合已取消")
            break
        except Exception as e:
            print(f"处理失败: {e}")


if __name__ == "__main__":
    main()
