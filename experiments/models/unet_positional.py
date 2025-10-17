import torch
import torch.nn as nn
import torch.nn.functional as F


class CenterAwareScaleModule(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        # 预测缩放因子和位置偏移
        self.scale_net = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // 2, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 2, 4, kernel_size=1, bias=True),  # 输出: scale_h, scale_w, offset_y, offset_x
            nn.Sigmoid()
        )
    
    def forward(self, x: torch.Tensor, is_center: bool = False) -> torch.Tensor:
        # Inverse affine map, independently parameterized for every example.
        params = self.scale_net(x).flatten(1)
        scale = (.12 + .88 * params[:, :2]).flip(1)
        if is_center:
            scale = .35 + .65 * scale
        delta = (params[:, 2:].flip(1) * 2 - 1) * (1 - scale)
        if is_center:
            delta = delta * 0
        theta = torch.cat([torch.diag_embed(1 / scale), (-delta / scale).unsqueeze(-1)], -1)
        grid = F.affine_grid(theta, x.shape, align_corners=False)
        return F.grid_sample(x, grid, align_corners=False)


class EmojiCenterDetector(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        # 用于判断哪张emoji更适合放在中心
        self.center_detector = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // 2, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 2, 1, kernel_size=1, bias=True),
            nn.Sigmoid()
        )
    
    def forward(self, emoji1_feat: torch.Tensor, emoji2_feat: torch.Tensor) -> torch.Tensor:
        # 预测每张emoji作为中心的适合度
        score1 = self.center_detector(emoji1_feat)
        score2 = self.center_detector(emoji2_feat)
        
        # 归一化得分
        total = score1 + score2 + 1e-8
        score1_norm = score1 / total
        score2_norm = score2 / total
        
        # 返回决策结果：1表示第一张适合做中心，0表示第二张适合做中心
        # 在训练时使用soft decision，在推理时使用hard decision
        if self.training:
            # 训练时使用概率加权
            return torch.cat([score1_norm, score2_norm], dim=1)
        else:
            # 推理时使用确定性决策
            return (score1 > score2).float().view(-1, 1)


class PositionalAttention(nn.Module):
    def __init__(self, channels: int, skip_channels: int = None):
        super().__init__()
        self.position_encoder = nn.Sequential(
            nn.Conv2d(2, channels // 4, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels // 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 4, channels, kernel_size=1, bias=True),
            nn.Sigmoid()
        )
        
        self.feature_processor = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True)
        )
        
        # 中心感知的空间权重生成器
        self.center_aware_weights = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, 1, kernel_size=1, bias=True),
            nn.Sigmoid()
        )
        
        # 如果提供了skip_channels，则创建通道适应层
        self.skip_channels = skip_channels
        if skip_channels is not None:
            self.skip_adapter = nn.Sequential(
                nn.Conv2d(skip_channels, channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(channels),
                nn.ReLU(inplace=True)
            )
    
    def forward(self, x: torch.Tensor, skip_x: torch.Tensor = None, center_mask: torch.Tensor = None) -> torch.Tensor:
        batch_size, _, height, width = x.size()
        device = x.device
        
        # 生成坐标编码
        y_coords = torch.linspace(0, 1, height, device=device).view(1, 1, -1, 1).repeat(batch_size, 1, 1, width)
        x_coords = torch.linspace(0, 1, width, device=device).view(1, 1, 1, -1).repeat(batch_size, 1, height, 1)
        
        # 增强中心区域的位置权重
        # 计算每个位置到中心的距离
        center_y = torch.full_like(y_coords, 0.5)
        center_x = torch.full_like(x_coords, 0.5)
        dist_to_center = torch.sqrt((y_coords - center_y)**2 + (x_coords - center_x)** 2)
        # 将距离转换为权重，中心权重高，边缘权重低
        center_weight = 1.0 - torch.clamp(dist_to_center * 1.5, 0.0, 1.0)
        
        pos_encoding = torch.cat([y_coords, x_coords], dim=1)
        pos_weight = self.position_encoder(pos_encoding)
        
        # 结合中心权重
        pos_weight = pos_weight * center_weight
        
        x = self.feature_processor(x)
        x = x * pos_weight
        
        if skip_x is not None:
            skip_adapted = self.skip_adapter(skip_x) if self.skip_channels is not None else skip_x
            spatial_att = self.center_aware_weights(skip_adapted)
            
            # 如果提供了center_mask，进一步调整空间注意力
            if center_mask is not None:
                # 确保center_mask是适合的形状 [batch_size, 1]
                if len(center_mask.shape) > 1 and center_mask.shape[1] > 1:
                    # 对于训练时的soft decision，取第一个决策值或平均值
                    center_mask = center_mask[:, 0:1].mean(dim=1, keepdim=True)
                
                # 重塑center_mask到适合的形状并复制到空间维度
                center_mask = center_mask.view(batch_size, 1, 1, 1).repeat(1, 1, height, width)
                # 根据哪张emoji是中心来调整注意力分布
                spatial_att = spatial_att * (1.0 - 0.5 * center_mask)  # 中心区域的注意力略微降低
            
            x = x * spatial_att + skip_adapted * (1 - spatial_att)
        
        return x


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, use_pos_attention: bool = False, skip_channels: int = None):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        self.use_pos_attention = use_pos_attention
        if use_pos_attention:
            # 传入skip_channels参数以便进行通道适配
            self.pos_attention = PositionalAttention(out_channels, skip_channels)

    def forward(self, x: torch.Tensor, skip_x: torch.Tensor = None, center_mask: torch.Tensor = None) -> torch.Tensor:
        x = self.block(x)
        if self.use_pos_attention:
            x = self.pos_attention(x, skip_x, center_mask)
        return x


class EmojiSeparator(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.emoji1_processor = ConvBlock(3, out_channels)
        self.emoji2_processor = ConvBlock(3, out_channels)
        self.scale_module1 = CenterAwareScaleModule(out_channels)
        self.scale_module2 = CenterAwareScaleModule(out_channels)
        self.center_detector = EmojiCenterDetector(out_channels)
        self.position_align = nn.Sequential(
            nn.Conv2d(out_channels * 2, out_channels * 2, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels * 2),
            nn.ReLU(inplace=True),
        )
    
    def forward(self, x: torch.Tensor) -> tuple:
        # 分离两个emoji并分别处理
        emoji1_feat = self.emoji1_processor(x[:, :3])
        emoji2_feat = self.emoji2_processor(x[:, 3:])
        
        # 检测哪张emoji更适合放在中心
        center_decision = self.center_detector(emoji1_feat, emoji2_feat)
        
        # 根据决策结果，调整每张emoji的大小和位置
        if self.training:
            # 训练时使用soft decision
            # 计算每张emoji作为中心的权重
            weight1, weight2 = center_decision[:, 0:1], center_decision[:, 1:2]
            
            # 以不同权重分别处理两种情况，然后加权组合
            # 情况1：emoji1作为中心
            emoji1_center = self.scale_module1(emoji1_feat, is_center=True)
            emoji2_peripheral = self.scale_module2(emoji2_feat, is_center=False)
            
            # 情况2：emoji2作为中心
            emoji1_peripheral = self.scale_module1(emoji1_feat, is_center=False)
            emoji2_center = self.scale_module2(emoji2_feat, is_center=True)
            
            # 加权组合
            emoji1_feat = weight1 * emoji1_center + weight2 * emoji1_peripheral
            emoji2_feat = weight1 * emoji2_peripheral + weight2 * emoji2_center
        else:
            # 推理时使用hard decision
            is_emoji1_center = (center_decision > 0.5).float()
            
            # 创建空张量来存储处理后的特征
            batch_size = x.size(0)
            processed_emoji1 = []
            processed_emoji2 = []
            
            # 对每个样本单独处理
            for i in range(batch_size):
                # 为当前样本确定是否作为中心
                current_is_center = bool(is_emoji1_center[i].item())
                
                # 处理当前样本的两个emoji
                # 注意：我们需要保持批次维度，所以使用unsqueeze(0)和squeeze(0)
                emoji1_i = self.scale_module1(emoji1_feat[i:i+1], is_center=current_is_center)
                emoji2_i = self.scale_module2(emoji2_feat[i:i+1], is_center=not current_is_center)
                
                # 存储处理后的特征
                processed_emoji1.append(emoji1_i)
                processed_emoji2.append(emoji2_i)
            
            # 将处理后的样本重新组合成批次
            emoji1_feat = torch.cat(processed_emoji1, dim=0)
            emoji2_feat = torch.cat(processed_emoji2, dim=0)
        
        # 组合特征并进行位置对齐
        combined_feat = torch.cat([emoji1_feat, emoji2_feat], dim=1)
        combined_feat = self.position_align(combined_feat)
        
        # 返回组合特征和中心决策结果
        return combined_feat, center_decision


class Down(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.conv = ConvBlock(in_channels, out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(x)
        x = self.conv(x)
        return x


class Up(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, use_pos_attention: bool = False, skip_channels: int = None):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        # 传入skip_channels以便ConvBlock中的PositionalAttention能够正确处理通道数
        self.conv = ConvBlock(in_channels, out_channels, use_pos_attention, skip_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor, center_mask: torch.Tensor = None) -> torch.Tensor:
        x = self.up(x)
        diff_y = skip.size(2) - x.size(2)
        diff_x = skip.size(3) - x.size(3)
        if diff_y != 0 or diff_x != 0:
            x = nn.functional.pad(x, (0, diff_x, 0, diff_y))
        x = torch.cat([skip, x], dim=1)
        x = self.conv(x, skip, center_mask)
        return x


class PositionalUNet(nn.Module):
    def __init__(self, in_channels: int = 6, out_channels: int = 3, base_channels: int = 64):
        super().__init__()
        self.inc = EmojiSeparator(in_channels, base_channels)
        
        self.down1 = Down(base_channels * 2, base_channels * 2)
        self.down2 = Down(base_channels * 2, base_channels * 4)
        self.down3 = Down(base_channels * 4, base_channels * 8)
        self.down4 = Down(base_channels * 8, base_channels * 8)

        # 在创建Up模块时，传入skip_channels参数以确保通道匹配
        self.up1 = Up(base_channels * 16, base_channels * 4, skip_channels=base_channels * 8)
        self.up2 = Up(base_channels * 8, base_channels * 2, skip_channels=base_channels * 4)
        self.up3 = Up(base_channels * 4, base_channels, use_pos_attention=True, skip_channels=base_channels * 2)
        self.up4 = Up(base_channels * 2, base_channels, use_pos_attention=True, skip_channels=base_channels)

        self.outc = nn.Conv2d(base_channels, out_channels, kernel_size=1)
        
        self.position_guide = nn.Sequential(
            nn.Conv2d(base_channels * 2, base_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels, base_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),
        )
        
        self.feature_alignment = nn.Sequential(
            nn.Conv2d(base_channels * 2, base_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 获取特征和中心决策
        x1, center_decision = self.inc(x)
        
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        # 在解码器中传递中心决策信息
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        
        position_guide = self.position_guide(x1)
        # 在上采样层使用位置感知注意力，并传入中心决策
        x = self.up3(x, x2, center_decision)
        
        aligned_features = self.feature_alignment(x1) + position_guide
        # 在最后一个上采样层也使用中心决策
        x = self.up4(x, aligned_features, center_decision)
        
        x = self.outc(x)
        return torch.tanh(x)