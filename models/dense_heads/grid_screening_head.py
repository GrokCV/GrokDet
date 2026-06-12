import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, List, Any
from mmengine.structures import InstanceData
from mmengine.model import bias_init_with_prob

from models.asyncdet_utils import CDCConv2d
from utils.builder import build_loss
from .base_dense_head import BaseDenseHead

class GridScreeningHead(BaseDenseHead):
    def __init__(self,
                 in_channels,
                 feat_channels=256,
                 num_convs=2, # 轻量化，减少层数
                 dropout_rate=0.0,
                 cdc_theta=0.5,
                 use_offset_head=True,
                 loss_cls=dict(type='FocalLoss', use_sigmoid=True, loss_weight=1.0),
                 loss_offset_weight=1.0,
                 init_cfg=dict(type='Normal', std=0.01),
                 **kwargs):
        super().__init__(init_cfg=init_cfg)
        
        self.loss_cls = build_loss(loss_cls)
        self.use_offset_head = use_offset_head
        self.loss_offset_weight = loss_offset_weight

        # --- 共享降维 Stem (Stride 32) ---
        self.shared_stem = nn.Sequential(
            CDCConv2d(in_channels, feat_channels, 3, padding=1, theta=cdc_theta),
            nn.ReLU())

        def _make_tower(use_dropout: bool) -> nn.Sequential:
            layers = []
            if use_dropout and dropout_rate > 0:
                layers.append(nn.Dropout2d(p=dropout_rate))

            for _ in range(max(num_convs - 1, 0)):
                layers.append(CDCConv2d(feat_channels, feat_channels, 3, padding=1, theta=cdc_theta))
                layers.append(nn.ReLU())
            return nn.Sequential(*layers)

        # --- 二分类分支 ---
        self.cls_subnet = _make_tower(use_dropout=True)
        # 1x1 会自动退化成普通卷积 (CDCConv2d 内部处理)
        self.cls_pred = CDCConv2d(feat_channels, 1, 1, theta=cdc_theta)

        # --- 偏移回归分支 (预测 dx, dy) ---
        self.offset_subnet = _make_tower(use_dropout=False) if self.use_offset_head else None
        self.offset_pred = nn.Conv2d(feat_channels, 2, 1) if self.use_offset_head else None

    def init_weights(self):
        super().init_weights()
        bias_cls = bias_init_with_prob(0.01)
        if self.cls_pred.bias is not None:
            nn.init.constant_(self.cls_pred.bias, bias_cls)
        # 偏移分支初始化为 0
        if self.offset_pred is not None:
            nn.init.constant_(self.offset_pred.weight, 0)
            nn.init.constant_(self.offset_pred.bias, 0)

    def forward(self, feats: Tuple[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        """前向传播
        
        Args:
            feats: 特征图元组，只使用 C5
            
        Returns:
            cls_score: 分类得分 (B, 1, H, W)
            offset_pred: 偏移预测 (B, 2, H, W)，范围约 [-0.5, 0.5]
        """
        c5_feat = feats[0]
        feat = self.shared_stem(c5_feat)
        cls_feat = self.cls_subnet(feat)
        cls_score = self.cls_pred(cls_feat)
        # 使用 tanh 将偏移限制在 [-0.5, 0.5] 范围内
        if self.offset_pred is not None:
            offset_feat = self.offset_subnet(feat)
            offset_pred = torch.tanh(self.offset_pred(offset_feat)) * 0.5
        else:
            offset_pred = None
        return cls_score, offset_pred

    def loss(self, x, batch_data_samples):
        cls_score, offset_pred = self(x)
        return self.loss_by_feat(cls_score, offset_pred, batch_data_samples)

    def loss_by_feat(self, cls_score: torch.Tensor, offset_pred: torch.Tensor, 
                     batch_data_samples: List[Any]) -> dict:
        """计算分类和偏移回归损失
        
        Args:
            cls_score: 分类得分 (B, 1, H, W)
            offset_pred: 偏移预测 (B, 2, H, W)
            batch_data_samples: 数据样本列表
            
        Returns:
            损失字典 {loss_cls, loss_offset}
        """
        device = cls_score.device
        gt_maps = []
        gt_offset_maps = []
        
        for ds in batch_data_samples:
            # 获取分类 GT
            gt_map = getattr(ds, 'gt_cls_map', None)
            if gt_map is None and hasattr(ds, 'metainfo'):
                gt_map = ds.metainfo.get('gt_cls_map', None)
            if gt_map is None:
                raise KeyError('gt_cls_map not found in batch_data_samples')
            gt_maps.append(torch.as_tensor(gt_map, device=device))
            
            # 获取偏移 GT (如果存在)
            gt_offset = getattr(ds, 'gt_offset_map', None)
            if gt_offset is None and hasattr(ds, 'metainfo'):
                gt_offset = ds.metainfo.get('gt_offset_map', None)
            if gt_offset is not None:
                gt_offset_maps.append(torch.as_tensor(gt_offset, device=device))

        gt_cls_maps = torch.stack(gt_maps).unsqueeze(1)  # (B, 1, H, W)

        # === 分类损失 ===
        valid_mask = (gt_cls_maps >= 0.0).float()
        cls_targets = gt_cls_maps.clamp(min=0.0)
        num_pos = (cls_targets == 1.0).sum().float()
        avg_factor = num_pos if num_pos > 0 else 1.0

        loss_cls = self.loss_cls(
            cls_score,
            cls_targets,
            weight=valid_mask,
            avg_factor=avg_factor)
        
        losses = dict(loss_cls=loss_cls)

        # DDP 下某些 batch 可能没有可用 offset 正样本，
        # 会导致 offset 分支参数未参与反向。始终挂接一个 0 值项，
        # 保证参数在每个 iteration 都进入计算图。
        if self.use_offset_head and offset_pred is not None:
            losses['loss_offset_dummy'] = offset_pred.sum() * 0.0
        
        # === 偏移回归损失 (仅在有 GT offset 时计算) ===
        if self.use_offset_head and offset_pred is not None and len(gt_offset_maps) > 0 and len(gt_offset_maps) == len(gt_maps):
            gt_offset_stack = torch.stack(gt_offset_maps)  # (B, 2, H, W)
            
            # 正样本掩码 (只在 gt_cls_map == 1.0 处计算；ignore 不参与 offset)
            pos_mask = (cls_targets == 1.0).squeeze(1)  # (B, H, W)
            
            if pos_mask.sum() > 0:
                # 对每个正样本位置计算 L1 损失
                pred_dx = offset_pred[:, 0, :, :]  # (B, H, W)
                pred_dy = offset_pred[:, 1, :, :]
                gt_dx = gt_offset_stack[:, 0, :, :]
                gt_dy = gt_offset_stack[:, 1, :, :]
                
                loss_offset = (
                    F.l1_loss(pred_dx[pos_mask], gt_dx[pos_mask], reduction='sum') +
                    F.l1_loss(pred_dy[pos_mask], gt_dy[pos_mask], reduction='sum')
                ) / pos_mask.sum().float()
                
                losses['loss_offset'] = loss_offset * self.loss_offset_weight
        
        return losses

    def predict(self, feats, batch_data_samples, rescale=False):
        """预测方法，返回包含 cls_heatmap 的 InstanceData 列表
        
        返回格式与 SingleStageDetector 兼容：
        - 返回 InstanceData 列表，会被设置为 data_sample.pred_instances
        - 同时在 InstanceData 中存储 gt_cls_map 以便评估使用
        """
        cls_score, offset_pred = self(feats)
        cls_prob = cls_score.sigmoid()
        
        results = []
        batch_size = cls_prob.shape[0]
        for i in range(batch_size):
            pred = InstanceData()
            # cls_heatmap 形状为 (1, H, W)，InstanceData 判定 Length=1
            pred.cls_heatmap = cls_prob[i]  
            
            # 将 gt_cls_map 也存储到预测结果中，以便筛选指标使用
            if batch_data_samples is not None and i < len(batch_data_samples):
                data_sample = batch_data_samples[i]
                
                gt_map = None
                if hasattr(data_sample, 'gt_cls_map'):
                    gt_map = data_sample.gt_cls_map
                elif hasattr(data_sample, 'metainfo') and 'gt_cls_map' in data_sample.metainfo:
                    gt_map = data_sample.metainfo['gt_cls_map']
                
                if gt_map is not None:
                    # 确保转为 Tensor
                    if not isinstance(gt_map, torch.Tensor):
                        gt_map = torch.tensor(gt_map, device=cls_prob.device)
                    else:
                        gt_map = gt_map.to(cls_prob.device)

                    # [关键修改] 维度对齐：(H, W) -> (1, H, W)
                    # 这样长度就变成了 1，与 cls_heatmap 一致，通过 InstanceData 校验
                    if gt_map.dim() == 2:
                        gt_map = gt_map.unsqueeze(0)
                        
                    pred.gt_cls_map = gt_map
            
            results.append(pred)
        
        return results
