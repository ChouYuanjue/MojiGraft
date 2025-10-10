"""Load registered triplets. The default path is deterministic for evaluation."""
import json
from pathlib import Path
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF


class EmojiFusionDataset(Dataset):
    def __init__(self, data_file, emoji_dir, fusion_dir, transform=None, *, training=False):
        self.data = json.loads(Path(data_file).read_text(encoding='utf8'))
        self.sources = Path(emoji_dir)
        self.targets = Path(fusion_dir)
        self.training = training
        self.transform = transform  # custom transforms operate on the stacked triplet

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        files = [self.sources / (item[k] + '.png') for k in ('emoji1', 'emoji2')]
        files.append(self.targets / item['fusion'])
        size = 286 if self.training else 256
        images = []
        for path in files:
            with Image.open(path) as im:
                bg = Image.new('RGBA', im.size, 'white')
                bg.alpha_composite(im.convert('RGBA'))
                images.append(TF.to_tensor(TF.resize(bg.convert('RGB'), [size, size])))
        x = torch.stack(images)
        if self.training:
            i, j = torch.randint(31, (2,)).tolist()
            x = x[:, :, i:i+256, j:j+256]
            if torch.rand(()) < .5:
                x = x.flip(-1)
        if self.transform:
            x = self.transform(x)
        x = x * 2 - 1
        return dict(item, input=torch.cat((x[0], x[1])), target=x[2])
