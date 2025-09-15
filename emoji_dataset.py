import os
import json
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms

class EmojiFusionDataset(Dataset):
    def __init__(self, data_file, emoji_dir, fusion_dir, transform=None):

        with open(data_file, 'r', encoding='utf-8') as f:
            self.data = json.load(f)
        
        self.emoji_dir = emoji_dir
        self.fusion_dir = fusion_dir
        
        if transform is None:

            self.transform = transforms.Compose([
                transforms.Resize((286, 286)),
                transforms.RandomCrop((256, 256)),
                transforms.RandomHorizontalFlip(),
                transforms.ColorJitter(brightness=0.2, contrast=0.2),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
            ])
        else:
            self.transform = transform
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]

        emoji1_path = os.path.join(self.emoji_dir, item['emoji1'] + '.png')
        emoji2_path = os.path.join(self.emoji_dir, item['emoji2'] + '.png')
        
        fusion_path = os.path.join(self.fusion_dir, item['fusion'])
        
        try:
            def to_rgb_wo_warning(path: str) -> Image.Image:
                img = Image.open(path)
                if img.mode == 'P' or img.mode == 'LA' or (img.mode == 'RGBA'):
                    img = img.convert('RGBA')
                    bg = Image.new('RGBA', img.size, (255, 255, 255, 255))
                    bg.paste(img, (0, 0), img)
                    return bg.convert('RGB')
                else:
                    return img.convert('RGB')

            emoji1 = to_rgb_wo_warning(emoji1_path)
            emoji2 = to_rgb_wo_warning(emoji2_path)
            fusion = to_rgb_wo_warning(fusion_path)
            
            if self.transform:
                emoji1 = self.transform(emoji1)
                emoji2 = self.transform(emoji2)
                fusion = self.transform(fusion)

            input_tensor = torch.cat([emoji1, emoji2], dim=0)
            
            return {
                'input': input_tensor,
                'target': fusion,
                'emoji1': item['emoji1'],
                'emoji2': item['emoji2']
            }
        except Exception as e:
            print(f"加载图像失败 {item['emoji1']}_{item['emoji2']}: {e}")
            return {
                'input': torch.zeros(6, 256, 256), 
                'target': torch.zeros(3, 256, 256),
                'emoji1': item['emoji1'],
                'emoji2': item['emoji2']
            }