# Copyright (c) AsyncDet. All rights reserved.
"""
CropFeaturePyramid: crop-level feature pyramid network

用于处理从全局特征图切取的局部特征块，
通过 Top-down + Lateral 融合构建局部多尺度特征。

特点:
- 输入外扩后的特征块 (消除边缘效应)
- 3x3 Conv (padding=0) 恢复原始尺寸
- 支持批量处理多个 RoI
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple
from mmengine.model import BaseModule


class CropFeaturePyramid(BaseModule):
    """局部特征金字塔网络
    
    对从全局 C2-C5 切取的局部特征块进行 FPN 融合。
    
    Args:
        in_channels (List[int]): 输入特征通道数 [C2, C3, C4, C5]
        out_channels (int): 输出特征通道数
        num_outs (int): 输出特征层数量
        start_level (int): 开始使用的输入特征层索引
        end_level (int): 结束使用的输入特征层索引 (-1 表示最后一层)
        conv_cfg (dict): 卷积配置
        norm_cfg (dict): 归一化配置
        init_cfg (dict): 权重初始化配置
    """
    
    def __init__(self,
                 in_channels: List[int],
                 out_channels: int = 256,
                 num_outs: int = 4,
                 start_level: int = 0,
                 end_level: int = -1,
                 conv_cfg: dict = None,
                 norm_cfg: dict = None,
                 init_cfg: dict = dict(
                     type='Xavier', layer='Conv2d', distribution='uniform')):
        super().__init__(init_cfg=init_cfg)
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_ins = len(in_channels)
        self.num_outs = num_outs
        
        if end_level == -1:
            self.backbone_end_level = self.num_ins
        else:
            self.backbone_end_level = end_level
            assert end_level <= len(in_channels)
        
        self.start_level = start_level
        self.end_level = end_level
        self.used_backbone_levels = self.backbone_end_level - self.start_level
        assert num_outs <= self.used_backbone_levels

        # Lateral convolutions (1x1)
        self.lateral_convs = nn.ModuleList()
        # FPN output convolutions (3x3, padding=0 消除边缘效应)
        self.fpn_convs = nn.ModuleList()
        
        for out_idx, i in enumerate(range(self.start_level, self.backbone_end_level)):
            l_conv = nn.Conv2d(in_channels[i], out_channels, 1)
            
            self.lateral_convs.append(l_conv)
            if out_idx < self.num_outs:
                # 关键: padding=0 消除外扩的边缘像素
                self.fpn_convs.append(nn.Conv2d(out_channels, out_channels, 3, padding=0))
    
    def forward(self, inputs: Tuple[torch.Tensor]) -> Tuple[torch.Tensor]:
        """
        前向传播
        
        Args:
            inputs: 外扩后的局部特征块 (C2, C3, C4, C5)
                    C2: (N, C, 18, 18)
                    C3: (N, C, 10, 10)
                    C4: (N, C, 6, 6)
                    C5: (N, C, 4, 4)
        
        Returns:
            局部 FPN 特征 (P2, P3, P4, P5)
                P2: (N, out_channels, 16, 16)
                P3: (N, out_channels, 8, 8)
                P4: (N, out_channels, 4, 4)
                P5: (N, out_channels, 2, 2)
        """
        assert len(inputs) == len(self.in_channels)
        
        # 1. Lateral connections
        laterals = [
            lateral_conv(inputs[i + self.start_level])
            for i, lateral_conv in enumerate(self.lateral_convs)
        ]
        
        # 2. Top-down pathway
        used_backbone_levels = len(laterals)
        for i in range(used_backbone_levels - 1, 0, -1):
            # 上采样到上一层尺寸 (需要考虑外扩后的尺寸)
            prev_shape = laterals[i - 1].shape[2:]
            laterals[i - 1] = laterals[i - 1] + F.interpolate(
                laterals[i], size=prev_shape, mode='nearest')
        
        # 3. Output convolutions (3x3, padding=0)
        outs = [
            self.fpn_convs[i](laterals[i])
            for i in range(self.num_outs)
        ]
        
        return tuple(outs)
