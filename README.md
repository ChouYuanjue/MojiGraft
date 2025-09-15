# AI Emoji Kitchen Lab

这是一个基于深度学习的表情符号（Emoji）融合项目，旨在于通过大模型实现Google Emoji Kitchen风格的表情符号融合，能够将两个不同的emoji融合成一个全新的、富有创意的emoji图像。

**WARNING!!!**: 这个项目为大一小登的首次尝试，暂时没有很好的融合效果，也没有很好的训练策略。目前只是长期项目的占位项目，后续会调整更好的训练策略。请不要视为可直接使用的项目。

## 项目概述

该项目（目前）使用UNet和SEUNet学习emoji之间的融合规律，自动生成两个输入emoji的融合版本。项目已包含完整的工作流程，从数据获取、预处理、模型训练到推理和演示，便于调试。

## 项目结构

```
├── .gitignore              
├── README.md               # 项目说明文档
├── emoji_dataset.py        # 数据集定义
├── emoji_fusion_demo.py    # 融合演示脚本
├── get_emoji_kitchen.py    # 获取Emoji Kitchen数据
├── infer.py                # 推理脚本
├── losses.py               # 损失函数定义
├── metrics.py              # 评估指标定义
├── models/                 
│   ├── __init__.py         # 模型初始化文件
│   ├── blocks.py           # 模型构建块
│   ├── emoji_fusion_model/ # 表情融合模型
│   ├── unet.py             # UNet模型定义
│   ├── unet_positional.py  # 带位置编码的UNet模型
│   └── unet_se.py          # 带SE模块的UNet模型
├── prepare_dataset.py      # 数据集准备脚本
├── render_emojis.py        # 渲染emoji图像
├── requirements.txt        # 项目依赖
├── resources/              
│   └── NotoColorEmoji-Regular.ttf # Emoji字体文件
├── test_train_unet.py      # UNet训练测试脚本
└── train_unet.py           # 模型训练主脚本
```

## 安装依赖

```bash
pip install -r requirements.txt
```

## 使用指南

### 1. 准备数据集

首先，下载Emoji Kitchen的融合图像数据：

```bash
python get_emoji_kitchen.py
```
再处理生成原始emoji图像：

```bash
python render_emojis.py
```

然后，准备训练数据集：

```bash
python prepare_dataset.py
```

这将在`dataset/processed/`目录下生成训练集、验证集和测试集的JSON文件。

### 2. 训练模型

使用以下命令训练模型：

```bash
# 默认使用SEUNet模型
python train_unet.py

# 也可以通过环境变量指定模型类型
MODEL=unet python train_unet.py
```

训练过程中，模型权重将保存在`outputs/unet/`目录下。

### 3. 融合Emoji

使用训练好的模型进行Emoji融合：

```bash
python infer.py --emoji1 path/to/first_emoji.png --emoji2 path/to/second_emoji.png --ckpt outputs/unet/epoch_10.pt --out output.png
```

### 4. 运行演示

```bash
python emoji_fusion_demo.py
```

演示脚本提供了一个交互式界面，可以方便地尝试不同emoji的融合效果。

## 模型架构

项目支持两种模型架构：

1. **UNet**：经典的U型编码器-解码器架构，广泛用于图像分割和生成任务。
2. **SEUNet**：在UNet的基础上加入了Squeeze-and-Excitation (SE)模块，能够自适应地调整通道间的依赖关系。
3. **UNet with Positional Encoding** ：结合了位置编码的UNet变体，增强模型对空间关系的理解。

两种模型都接受6通道输入（两个3通道RGB图像的拼接），输出3通道RGB图像。

## 技术细节

- **数据预处理**：将输入图像调整为256×256大小，并进行归一化处理。
- **损失函数**：使用L1损失和SSIM损失的加权组合（L1SSIMLoss）。
- **优化器**：使用AdamW优化器，学习率为2e-4。
- **训练策略**：实现了指数移动平均（Exponential Moving Average）来提高模型性能。

## 注意事项

1. 训练模型需要较长时间和一定的计算资源，建议使用GPU加速。
2. 数据集中的emoji文件名使用Unicode编码格式（如`u1f600.png`）。
3. 运行演示脚本需要在`resources/`目录下放置`NotoColorEmoji-Regular.ttf`字体文件。

## 未来工作

- 使用更合理的loss处理
- 扩展模型架构，尝试更先进的生成模型
- 改进融合效果，增强结果的视觉质量和创意性


## License

[MIT License](LICENSE)