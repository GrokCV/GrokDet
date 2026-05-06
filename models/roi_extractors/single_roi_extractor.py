import torch
import torch.nn as nn
import torch.nn.functional as F


class SingleRoIExtractor(nn.Module):
    """从单层特征图中提取RoI特征。

    如果有多个输入特征层，每个RoI会根据其尺度映射到对应的层级。
    映射规则来自FPN论文 (https://arxiv.org/abs/1612.03144)。

    Args:
        roi_layer (dict): RoI层的配置。
        out_channels (int): RoI层的输出通道数。
        featmap_strides (list[int]): 输入特征图的步长。
        finest_scale (int): 映射到0级特征层的尺度阈值。默认为56。
    """

    def __init__(self,
                 roi_layer,
                 out_channels,
                 featmap_strides,
                 finest_scale=56):
        super().__init__()
        self.roi_layers = self.build_roi_layers(roi_layer, featmap_strides)
        self.out_channels = out_channels
        self.featmap_strides = featmap_strides
        self.finest_scale = finest_scale
        
    def build_roi_layers(self, layer_cfg, featmap_strides):
        """构建每个特征层的RoI操作。
        
        Args:
            layer_cfg (dict): RoI层的配置。
            featmap_strides (list[int]): 特征图的步长。
            
        Returns:
            nn.ModuleList: 每个特征层的RoI提取模块。
        """
        cfg = layer_cfg.copy()
        layer_type = cfg.pop('type')
        
        # 目前仅支持RoIAlign
        assert layer_type == 'RoIAlign', f'不支持的RoI类型: {layer_type}'
        
        roi_layers = nn.ModuleList([
            RoIAlign(
                output_size=cfg['output_size'],
                spatial_scale=1.0 / s,
                sampling_ratio=cfg.get('sampling_ratio', 0),
                aligned=cfg.get('aligned', True))
            for s in featmap_strides
        ])
        return roi_layers

    def map_roi_levels(self, rois, num_levels):
        """根据RoI的尺度将其映射到对应的特征层级。
        
        映射规则:
        - scale < finest_scale * 2: level 0
        - finest_scale * 2 <= scale < finest_scale * 4: level 1
        - finest_scale * 4 <= scale < finest_scale * 8: level 2
        - scale >= finest_scale * 8: level 3
        
        Args:
            rois (Tensor): 输入的RoI，形状为(k, 5)。
            num_levels (int): 特征层的总数。
            
        Returns:
            Tensor: 每个RoI对应的层级索引(从0开始)，形状为(k,)。
        """
        scale = torch.sqrt(
            (rois[:, 3] - rois[:, 1]) * (rois[:, 4] - rois[:, 2]))
        target_lvls = torch.floor(torch.log2(scale / self.finest_scale + 1e-6))
        target_lvls = target_lvls.clamp(min=0, max=num_levels - 1).long()
        return target_lvls

    def roi_rescale(self, rois, scale_factor):
        """按比例缩放RoI坐标。
        
        Args:
            rois (Tensor): RoI，形状为(n, 5)。
            scale_factor (float): 缩放因子。
            
        Returns:
            Tensor: 缩放后的RoI。
        """
        cx = (rois[:, 1] + rois[:, 3]) * 0.5
        cy = (rois[:, 2] + rois[:, 4]) * 0.5
        w = rois[:, 3] - rois[:, 1]
        h = rois[:, 4] - rois[:, 2]
        new_w = w * scale_factor
        new_h = h * scale_factor
        x1 = cx - new_w * 0.5
        x2 = cx + new_w * 0.5
        y1 = cy - new_h * 0.5
        y2 = cy + new_h * 0.5
        new_rois = torch.stack((rois[:, 0], x1, y1, x2, y2), dim=-1)
        return new_rois

    def forward(self, feats, rois, roi_scale_factor=None):
        """提取RoI特征。
        
        Args:
            feats (tuple[Tensor]): 多尺度特征图。
            rois (Tensor): RoI，形状为(n, 5)，第一列表示每个RoI所属的批次索引。
            roi_scale_factor (float, optional): RoI缩放因子。默认为None。
            
        Returns:
            Tensor: RoI特征。
        """
        # 确保RoI和特征的数据类型一致
        rois = rois.type_as(feats[0])
        
        # 获取RoI层的输出大小
        out_size = self.roi_layers[0].output_size
        num_levels = len(feats)
        
        # 初始化输出特征
        roi_feats = feats[0].new_zeros(
            rois.size(0), self.out_channels, *out_size)

        # 如果只有一个特征层级
        if num_levels == 1:
            if len(rois) == 0:
                return roi_feats
            return self.roi_layers[0](feats[0], rois)

        # 将RoI映射到对应的特征层级
        target_lvls = self.map_roi_levels(rois, num_levels)

        # 如果需要，对RoI进行缩放
        if roi_scale_factor is not None:
            rois = self.roi_rescale(rois, roi_scale_factor)

        # 对每个层级进行RoI特征提取
        for i in range(num_levels):
            mask = target_lvls == i
            inds = mask.nonzero(as_tuple=False).squeeze(1)
            if inds.numel() > 0:
                rois_ = rois[inds]
                roi_feats_t = self.roi_layers[i](feats[i], rois_)
                roi_feats[inds] = roi_feats_t
            else:
                # 为了避免计算图不完整导致的运行时错误，
                # 我们添加一个虚拟操作
                roi_feats += sum(
                    x.view(-1)[0]
                    for x in self.parameters()) * 0. + feats[i].sum() * 0.

        return roi_feats


class RoIAlign(nn.Module):
    """RoIAlign模块的简单实现。
    
    Args:
        output_size (tuple): 输出特征的大小。
        spatial_scale (float): 输入特征图相对于原始图像的缩放比例。
        sampling_ratio (int): 采样点数量。0表示自适应。
        aligned (bool): 是否使用aligned版本。
    """
    
    def __init__(self,
                 output_size,
                 spatial_scale,
                 sampling_ratio=0,
                 aligned=True):
        super().__init__()
        
        if isinstance(output_size, int):
            output_size = (output_size, output_size)
            
        self.output_size = output_size
        self.spatial_scale = spatial_scale
        self.sampling_ratio = sampling_ratio
        self.aligned = aligned

    def forward(self, features, rois):
        """前向传播。
        
        Args:
            features (Tensor): 输入特征图。
            rois (Tensor): RoI框，形状为(n, 5)。
            
        Returns:
            Tensor: RoI特征。
        """
        return torch.ops.torchvision.roi_align(
            features,
            rois,
            self.spatial_scale,
            self.output_size[0],
            self.output_size[1],
            self.sampling_ratio,
            self.aligned) 