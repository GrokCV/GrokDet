# Copyright (c) AsyncDet. All rights reserved.
"""
AsyncDet: 端到端异步检测器

核心设计:
- 共享 Backbone: 单个 ResNet-50 提取 C2-C5 特征
- Feature Crop: 从全局特征图切取局部特征块
- Local FPN: 对局部特征进行金字塔融合
- 端到端训练: 联合 Stage 1 + Stage 2 损失

处理流程:
1. 共享 Backbone 提取全局 C2, C3, C4, C5
2. Stage 1: C5 → GridScreeningHead → Heatmap → RoIs
3. Feature Crop: 根据 RoIs 从 C2-C5 切取局部特征块
4. Local FPN: 局部特征融合 → P2, P3, P4, P5
5. Stage 2: FCOSHead → 检测结果
6. 坐标还原到原图
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from typing import List, Tuple, Union, Optional
from torchvision.ops import roi_align

from mmengine.structures import InstanceData

from structures import DetDataSample, SampleList
from utils.builder import build_backbone, build_head, build_neck
from models.asyncdet_utils import truncated_nms
from .base import BaseDetector


class AsyncDet(BaseDetector):
    """共享 Backbone 的异步双阶段检测器
    
    Args:
        backbone (dict): 共享 Backbone 配置 (输出 C2-C5)
        screen_head (dict): Stage 1 GridScreeningHead 配置
        neck (dict): CropFeaturePyramid 配置
        bbox_head (dict): Stage 2 检测头 (FCOSHead) 配置
        crop_size (int): 原图切片大小 (像素)，默认 64
        screen_stride (int): Stage 1 特征图步长，默认 32
        screen_conf_thr (float): 筛选置信度阈值
        feature_expand (int): 特征切片外扩像素数，默认 1
        score_alpha (float): Stage 1 置信度加权指数
        score_beta (float): Stage 2 得分加权指数
        train_cfg (dict): 训练配置
        test_cfg (dict): 测试配置
        data_preprocessor (dict): 数据预处理配置
        init_cfg (dict): 权重初始化配置
    """
    
    # 各特征层的 stride 映射
    FEATURE_STRIDES = {
        0: 4,   # C2
        1: 8,   # C3
        2: 16,  # C4
        3: 32,  # C5
    }
    
    def __init__(self,
                 backbone: dict,
                 screen_head: dict,
                 neck: dict,
                 bbox_head: dict,
                 crop_size: int = 64,
                 screen_stride: int = 32,
                 screen_conf_thr: float = 0.4,
                 max_stage1_crops: Optional[int] = None,
                 feature_expand: int = 1,
                 score_alpha: float = 0.5,
                 score_beta: float = 1.0,
                 train_cfg: Optional[dict] = None,
                 test_cfg: Optional[dict] = None,
                 data_preprocessor: Optional[dict] = None,
                 init_cfg: Optional[dict] = None):
        super().__init__(data_preprocessor=data_preprocessor, init_cfg=init_cfg)
        
        # --- Build AsyncDet Backbone ---
        self.backbone = build_backbone(backbone)
        
        # --- Build Stage 1 (Screening) ---
        self.screen_head = build_head(screen_head)
        
        # --- Build Stage 2 (Fine Detection) ---
        self.neck = build_neck(neck)
        
        # 为 bbox_head 设置 train_cfg 和 test_cfg
        bbox_head = bbox_head.copy()
        if train_cfg is not None:
            bbox_head.update(train_cfg=train_cfg.get('fine', train_cfg))
        if test_cfg is not None:
            bbox_head.update(test_cfg=test_cfg.get('fine', test_cfg))
        self.bbox_head = build_head(bbox_head)
        
        self.crop_size = crop_size
        self.screen_stride = screen_stride
        self.screen_conf_thr = screen_conf_thr
        self.max_stage1_crops = max_stage1_crops
        self.feature_expand = feature_expand
        self.score_alpha = score_alpha
        self.score_beta = score_beta
        self.train_cfg = train_cfg
        self.test_cfg = test_cfg
        
        # 是否使用 Stage 1 预测结果作为 Stage 2 的训练 RoIs（包含负样本）
        # True: 使用 Stage 1 热力图预测（含 FP 负样本）
        # False: 仅使用 GT 对应的 Grid（全正样本）
        self.use_stage1_rois = train_cfg.get('use_stage1_rois', True) if train_cfg else True
    
    def _get_feature_crop_size(self, level_idx: int, with_expand: bool = True) -> int:
        """计算指定特征层的切片尺寸
        
        Args:
            level_idx: 特征层索引 (0=C2, 1=C3, 2=C4, 3=C5)
            with_expand: 是否包含外扩
            
        Returns:
            特征切片尺寸
        """
        stride = self.FEATURE_STRIDES[level_idx]
        base_size = self.crop_size // stride
        if with_expand:
            return base_size + 2 * self.feature_expand
        return base_size
    
    def _feature_crop(self, 
                      features: Tuple[torch.Tensor],
                      centers: torch.Tensor,
                      img_shape: Tuple[int, int]) -> Tuple[List[torch.Tensor], torch.Tensor]:
        """从全局特征图切取局部特征块 (使用 ROIAlign)
        
        使用 torchvision.ops.roi_align 替代手动循环切片，优势：
        - CUDA 并行处理所有 RoI
        - 双线性插值无量化误差
        - 支持梯度回传
        
        Args:
            features: 全局特征 (C2, C3, C4, C5), 每个形状 (B, C, H, W)
            centers: RoI 中心点坐标 (N, 2) [cx, cy] 原图像素坐标
            img_shape: 原图尺寸 (H, W)
            
        Returns:
            cropped_features: 每层的裁剪特征列表 (C2, C3, C4, C5)
            valid_mask: 有效 RoI 索引
        """
        device = features[0].device
        num_rois = centers.shape[0]
        
        # 处理空 RoI 的情况
        if num_rois == 0:
            cropped_features = tuple(
                torch.empty(0, feat.shape[1], 
                           self._get_feature_crop_size(i), 
                           self._get_feature_crop_size(i),
                           device=device)
                for i, feat in enumerate(features)
            )
            valid_mask = torch.tensor([], dtype=torch.long, device=device)
            return cropped_features, valid_mask
        
        # 对每个特征层应用 ROIAlign
        # 注意：各层覆盖的原图区域不同！
        # - C2 (stride=4,  output=18x18): 覆盖 18*4  = 72x72 原图像素
        # - C3 (stride=8,  output=10x10): 覆盖 10*8  = 80x80 原图像素
        # - C4 (stride=16, output=6x6):   覆盖 6*16  = 96x96 原图像素
        # - C5 (stride=32, output=4x4):   覆盖 4*32  = 128x128 原图像素
        # 这与原硬切片逻辑一致，确保 ROIAlign 是 1:1 采样而非缩放
        
        batch_idx = torch.zeros(num_rois, device=device)
        
        cropped_features = []
        for level_idx, feat in enumerate(features):
            stride = self.FEATURE_STRIDES[level_idx]
            output_size = self._get_feature_crop_size(level_idx)  # 各层不同: 18, 10, 6, 4
            
            # 根据该层的 output_size 和 stride 计算对应的原图 bbox 范围
            # 这样 ROIAlign 就是 1:1 采样，不会产生缩放
            half_crop = (output_size * stride) // 2
            
            x1 = centers[:, 0] - half_crop
            y1 = centers[:, 1] - half_crop
            x2 = centers[:, 0] + half_crop
            y2 = centers[:, 1] + half_crop
            rois = torch.stack([batch_idx, x1, y1, x2, y2], dim=1)
            
            # spatial_scale = 1/stride，告诉 ROIAlign 特征图相对原图的缩放比例
            crop = roi_align(
                feat, 
                rois, 
                output_size=(output_size, output_size),
                spatial_scale=1.0 / stride,
                aligned=True  # 使用改进的对齐模式，避免偏移
            )
            cropped_features.append(crop)
        
        valid_mask = torch.arange(num_rois, device=device)
        return tuple(cropped_features), valid_mask
    
    def _get_rois_from_heatmap(self, 
                                heatmap: torch.Tensor,
                                offset_pred: Optional[torch.Tensor] = None,
                                return_grid_coords: bool = False) -> Tuple[torch.Tensor, ...]:
        """从热力图提取 RoI 中心点
        
        Args:
            heatmap: 筛选热力图 (1, 1, H/32, W/32)
            offset_pred: 偏移预测 (1, 2, H/32, W/32)，可选
            
        Returns:
            centers: RoI 中心点坐标 (N, 2) [cx, cy]
            confidences: Stage 1 置信度 (N,)
        """
        mask = heatmap[0, 0] > self.screen_conf_thr
        y_idxs, x_idxs = torch.where(mask)
        
        if len(x_idxs) == 0:
            if return_grid_coords:
                return None, None, None
            return None, None
        
        # 映射到原图坐标 (应用偏移修正)
        if offset_pred is not None:
            # 获取预测的偏移量 (范围约 [-0.5, 0.5])
            dx = offset_pred[0, 0, y_idxs, x_idxs]  # (N,)
            dy = offset_pred[0, 1, y_idxs, x_idxs]  # (N,)
            # 修正后的中心: (grid_idx + 0.5 + offset) * stride
            cx = (x_idxs.float() + 0.5 + dx) * self.screen_stride
            cy = (y_idxs.float() + 0.5 + dy) * self.screen_stride
        else:
            # 无偏移，使用网格中心
            cx = x_idxs.float() * self.screen_stride + self.screen_stride // 2
            cy = y_idxs.float() * self.screen_stride + self.screen_stride // 2
        
        centers = torch.stack([cx, cy], dim=1)
        
        # 获取置信度
        confidences = heatmap[0, 0, y_idxs, x_idxs]

        # 阈值筛选后再做预算截断：保留分数最高的候选，避免低阈值时 crop 爆炸。
        if (self.max_stage1_crops is not None and self.max_stage1_crops > 0
                and confidences.numel() > self.max_stage1_crops):
            keep = torch.argsort(confidences, descending=True)[:self.max_stage1_crops]
            centers = centers[keep]
            confidences = confidences[keep]
            x_idxs = x_idxs[keep]
            y_idxs = y_idxs[keep]

        if return_grid_coords:
            grid_coords = torch.stack([x_idxs, y_idxs], dim=1)
            return centers, confidences, grid_coords
        return centers, confidences
    
    def _get_crop_coords(self, centers: torch.Tensor) -> torch.Tensor:
        """计算切片左上角坐标
        
        Args:
            centers: RoI 中心点 (N, 2) [cx, cy]
            
        Returns:
            coords: 切片左上角坐标 (N, 2) [x1, y1]
        """
        half_size = self.crop_size // 2
        coords = centers.clone()
        coords[:, 0] -= half_size
        coords[:, 1] -= half_size
        return coords
    
    def _get_gt_rois(self,
                     gt_instances: InstanceData,
                     img_shape: Tuple[int, int],
                     return_grid_coords: bool = False) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """从 GT bboxes 提取训练用的 RoI 中心点（应用 GT offset 修正）
        
        对于每个 GT bbox，使用其真实中心作为 Anchor 中心，
        使训练时的 Anchor 定位与推理时（应用 offset 后）行为一致。
        
        Args:
            gt_instances: GT 实例，包含 bboxes (N, 4)
            img_shape: 图像尺寸 (H, W)
            
        Returns:
            centers: 所有 RoI 中心点 (M, 2) [cx, cy]，已修正到目标真实中心
        """
        device = gt_instances.bboxes.device
        H, W = img_shape
        
        # 计算 Grid 尺寸
        grid_h = H // self.screen_stride
        grid_w = W // self.screen_stride
        
        # 收集所有被 GT 覆盖的 Grid 对应的真实中心点（去重）
        grid_to_center = {}  # (gx, gy) -> (cx, cy)
        
        for bbox in gt_instances.bboxes:
            x1, y1, x2, y2 = bbox.tolist()
            
            # 计算 bbox 真实中心
            cx = (x1 + x2) / 2
            cy = (y1 + y2) / 2
            
            # 映射到 Grid 坐标
            gx = int(cx / self.screen_stride)
            gy = int(cy / self.screen_stride)
            
            # 确保在有效范围内
            gx = max(0, min(gx, grid_w - 1))
            gy = max(0, min(gy, grid_h - 1))
            
            # 直接使用目标的真实中心作为 Anchor 中心（而非 Grid 中心）
            grid_to_center[(gx, gy)] = (cx, cy)
        
        if len(grid_to_center) == 0:
            if return_grid_coords:
                return None, None
            return None
        
        # 转换为 Tensor
        centers = torch.tensor(
            list(grid_to_center.values()), 
            dtype=torch.float32, 
            device=device
        )
        
        if return_grid_coords:
            grid_coords = torch.tensor(
                list(grid_to_center.keys()),
                dtype=torch.long,
                device=device
            )
            return centers, grid_coords
        return centers

    def _get_all_gt_centers(self, gt_instances: InstanceData) -> Optional[torch.Tensor]:
        """Return one oracle crop center for every GT bbox without grid dedup."""
        if len(gt_instances.bboxes) == 0:
            return None

        bboxes = gt_instances.bboxes
        cx = (bboxes[:, 0] + bboxes[:, 2]) * 0.5
        cy = (bboxes[:, 1] + bboxes[:, 3]) * 0.5
        return torch.stack([cx, cy], dim=1)

    def _get_stage1_centers_at_gt_grids(self,
                                        gt_instances: InstanceData,
                                        offset_pred: Optional[torch.Tensor],
                                        img_shape: Tuple[int, int]) -> Optional[torch.Tensor]:
        """Return Stage1-predicted centers at each GT center grid.

        This is an oracle diagnostic: it bypasses Stage1 thresholding/recall and
        tests whether Stage1 offset centers alone are good crops for Stage2.
        """
        if len(gt_instances.bboxes) == 0:
            return None

        H, W = img_shape
        grid_h = H // self.screen_stride
        grid_w = W // self.screen_stride
        bboxes = gt_instances.bboxes
        gt_cx = (bboxes[:, 0] + bboxes[:, 2]) * 0.5
        gt_cy = (bboxes[:, 1] + bboxes[:, 3]) * 0.5
        gx = torch.clamp((gt_cx / self.screen_stride).long(), min=0, max=grid_w - 1)
        gy = torch.clamp((gt_cy / self.screen_stride).long(), min=0, max=grid_h - 1)

        if offset_pred is not None:
            dx = offset_pred[0, 0, gy, gx]
            dy = offset_pred[0, 1, gy, gx]
        else:
            dx = torch.zeros_like(gt_cx)
            dy = torch.zeros_like(gt_cy)

        cx = (gx.float() + 0.5 + dx) * self.screen_stride
        cy = (gy.float() + 0.5 + dy) * self.screen_stride
        return torch.stack([cx, cy], dim=1)

    def _replace_stage1_hit_grids_with_gt_centers(self,
                                                  gt_instances: InstanceData,
                                                  stage1_centers: torch.Tensor,
                                                  stage1_grid_coords: torch.Tensor,
                                                  img_shape: Tuple[int, int],
                                                  keep_fp: bool = True) -> Optional[torch.Tensor]:
        """Use Stage1 filtering, but give GT-hit grids oracle GT centers.

        If keep_fp=True, all Stage1 selected FP crops are preserved and only TP
        grid centers are replaced. If keep_fp=False, only recalled GT centers are
        returned, measuring the pure Stage1 filtering recall ceiling.
        """
        gt_centers, gt_grid_coords = self._get_gt_rois(
            gt_instances, img_shape, return_grid_coords=True)
        if gt_centers is None or stage1_centers is None or stage1_grid_coords is None:
            return None

        stage1_keys = stage1_grid_coords[:, 0] * 10000 + stage1_grid_coords[:, 1]
        gt_keys = gt_grid_coords[:, 0] * 10000 + gt_grid_coords[:, 1]

        if keep_fp:
            centers = stage1_centers.clone()
            for gt_idx in range(len(gt_centers)):
                hit = stage1_keys == gt_keys[gt_idx]
                if hit.any():
                    centers[hit] = gt_centers[gt_idx]
            return centers

        recalled_centers = []
        for gt_idx in range(len(gt_centers)):
            if (stage1_keys == gt_keys[gt_idx]).any():
                recalled_centers.append(gt_centers[gt_idx])

        if len(recalled_centers) == 0:
            return None
        return torch.stack(recalled_centers, dim=0)
    
    def _generate_offset_targets(self, 
                                  gt_instances: InstanceData, 
                                  img_shape: Tuple[int, int]) -> torch.Tensor:
        """为每个 GT 生成偏移目标
        
        对于每个 GT bbox 中心所在的 Grid 单元，计算该中心相对于 Grid 中心的偏移。
        偏移范围归一化到 [-0.5, 0.5]，表示相对于 Grid 的分数偏移。
        
        Args:
            gt_instances: GT 实例，包含 bboxes (N, 4)
            img_shape: 图像尺寸 (H, W)
            
        Returns:
            offset_map: (2, grid_h, grid_w) 偏移目标图
        """
        device = gt_instances.bboxes.device
        H, W = img_shape
        
        # 计算 Grid 尺寸
        grid_h = H // self.screen_stride
        grid_w = W // self.screen_stride
        
        # 初始化偏移图 (默认值为 0)
        offset_map = torch.zeros((2, grid_h, grid_w), dtype=torch.float32, device=device)
        
        for bbox in gt_instances.bboxes:
            x1, y1, x2, y2 = bbox.tolist()
            
            # 计算 bbox 中心
            cx = (x1 + x2) / 2
            cy = (y1 + y2) / 2
            
            # 映射到 Grid 坐标 (浮点数)
            gx_float = cx / self.screen_stride
            gy_float = cy / self.screen_stride
            
            # Grid 索引 (整数)
            gx = int(gx_float)
            gy = int(gy_float)
            
            # 确保在有效范围内
            gx = max(0, min(gx, grid_w - 1))
            gy = max(0, min(gy, grid_h - 1))
            
            # 计算偏移: offset = (center / stride) - grid_idx - 0.5
            # 结果在 [-0.5, 0.5] 范围内
            dx = gx_float - gx - 0.5
            dy = gy_float - gy - 0.5
            
            offset_map[0, gy, gx] = dx
            offset_map[1, gy, gx] = dy
        
        return offset_map
    
    def _transform_gt_to_local(self, 
                               gt_bboxes: torch.Tensor, 
                               gt_labels: torch.Tensor,
                               crop_coord: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """将 GT bboxes 转换为 crop 局部坐标
        
        Args:
            gt_bboxes: 全局 GT bboxes (N, 4)
            gt_labels: GT 标签 (N,)
            crop_coord: crop 左上角坐标 (2,) [x1, y1]
            
        Returns:
            local_bboxes: 局部坐标系下的 bboxes (M, 4)
            local_labels: 对应的标签 (M,)
        """
        offset_x, offset_y = crop_coord[0].item(), crop_coord[1].item()
        
        # 转换到局部坐标
        local_bboxes = gt_bboxes.clone()
        local_bboxes[:, 0] -= offset_x
        local_bboxes[:, 1] -= offset_y
        local_bboxes[:, 2] -= offset_x
        local_bboxes[:, 3] -= offset_y
        
        # 裁剪到 crop 范围内
        local_bboxes[:, 0].clamp_(min=0, max=self.crop_size)
        local_bboxes[:, 1].clamp_(min=0, max=self.crop_size)
        local_bboxes[:, 2].clamp_(min=0, max=self.crop_size)
        local_bboxes[:, 3].clamp_(min=0, max=self.crop_size)
        
        # 筛选有效的 bbox (宽高 > 0)
        widths = local_bboxes[:, 2] - local_bboxes[:, 0]
        heights = local_bboxes[:, 3] - local_bboxes[:, 1]
        valid = (widths > 1) & (heights > 1)
        
        return local_bboxes[valid], gt_labels[valid]

    def extract_feat(self, batch_inputs: torch.Tensor) -> Tuple[torch.Tensor]:
        """提取共享 Backbone 特征
        
        Args:
            batch_inputs: 输入图像 (B, 3, H, W)
            
        Returns:
            多尺度特征 (C2, C3, C4, C5)
        """
        return self.backbone(batch_inputs)
    
    def loss(self, batch_inputs: torch.Tensor,
             batch_data_samples: SampleList) -> dict:
        """计算端到端训练损失
        
        训练流程:
        1. 共享 Backbone 提取 C2-C5
        2. Stage 1: GridScreeningHead 损失
        3. 从 GT 生成训练 RoIs
        4. Feature Crop + Local FPN
        5. Stage 2: FCOSHead 损失
        
        Args:
            batch_inputs: 输入图像批次 (B, 3, H, W)
            batch_data_samples: 数据样本列表
            
        Returns:
            损失字典 (包含 Stage 1 + Stage 2 损失)
        """
        B, C, H, W = batch_inputs.shape
        device = batch_inputs.device
        
        # 提取共享特征
        features = self.extract_feat(batch_inputs)
        
        # ========== Stage 1 损失 ==========
        # 仅在启用 offset 分支时生成偏移目标
        use_offset_head = getattr(self.screen_head, 'use_offset_head', True)
        if use_offset_head:
            for img_idx in range(B):
                data_sample = batch_data_samples[img_idx]
                gt_instances = data_sample.gt_instances
                if len(gt_instances.bboxes) > 0:
                    offset_map = self._generate_offset_targets(gt_instances, (H, W))
                    data_sample.gt_offset_map = offset_map
                else:
                    # 空 GT 图片，创建全零的 offset_map
                    grid_h = H // self.screen_stride
                    grid_w = W // self.screen_stride
                    data_sample.gt_offset_map = torch.zeros((2, grid_h, grid_w), device=device)
        
        c5_feat = (features[-1],)  # GridScreeningHead 期望 tuple
        loss_screen = self.screen_head.loss(c5_feat, batch_data_samples)
        
        losses = {}
        for k, v in loss_screen.items():
            losses[f'screen_{k}'] = v

        # DDP 训练下，Stage 2 可能因动态分支在部分 rank 上无有效样本。
        # 这里始终挂接一个 0 值损失到 neck/bbox_head 参数图，保证每个 rank
        # 每个 iteration 的梯度通信拓扑一致，避免 collective mismatch。
        stage2_dummy_loss = torch.zeros((), device=device)
        for p in self.neck.parameters():
            if p.requires_grad:
                stage2_dummy_loss = stage2_dummy_loss + p.sum() * 0.0
        for p in self.bbox_head.parameters():
            if p.requires_grad:
                stage2_dummy_loss = stage2_dummy_loss + p.sum() * 0.0
        losses['fine_loss_dummy'] = stage2_dummy_loss
        
        # ========== Stage 2 损失 ==========
        # 注意：DDP 模式下，所有 GPU 必须执行相同的代码路径
        # 不能使用 continue 跳过某些图片，否则会导致 all_reduce 死锁
        # 解决方案：收集所有 batch 的数据后统一处理
        
        # 收集所有图片的有效 crops 和对应的 GT
        all_cropped_features = [[] for _ in range(len(features))]  # 每层一个列表
        all_crop_data_samples = []
        valid_img_count = 0
        
        for img_idx in range(B):
            data_sample = batch_data_samples[img_idx]
            gt_instances = data_sample.gt_instances
            
            # 跳过空 GT 的图片（这不会影响 DDP 同步，因为不涉及前向传播）
            if len(gt_instances.bboxes) == 0:
                continue

            # 获取该图片的特征
            img_features = tuple(feat[img_idx:img_idx+1] for feat in features)
            
            # ====== 混合策略：Stage 1 预测优先 + GT 保底 ======
            # 保留所有 Stage1 预测 crop（包括 FP）给 Stage2 作为负/难样本；
            # 对 GT 所在 grid，优先使用 Stage1 offset 后的中心，只有漏掉的 GT grid
            # 才补一个 GT center，避免训练/推理中心分布不一致。
            gt_centers, gt_grid_coords = self._get_gt_rois(
                gt_instances, (H, W), return_grid_coords=True)
            
            stage1_centers = None
            stage1_grid_coords = None
            if self.use_stage1_rois:
                with torch.no_grad():
                    img_c5 = (features[-1][img_idx:img_idx+1],)
                    img_cls_score, img_offset_pred = self.screen_head(img_c5)
                    img_heatmap = img_cls_score.sigmoid()
                stage1_centers, _, stage1_grid_coords = self._get_rois_from_heatmap(
                    img_heatmap,
                    img_offset_pred if use_offset_head else None,
                    return_grid_coords=True)
            
            if stage1_centers is not None:
                centers = stage1_centers

                if gt_centers is not None:
                    stage1_keys = stage1_grid_coords[:, 0] * 10000 + stage1_grid_coords[:, 1]
                    gt_keys = gt_grid_coords[:, 0] * 10000 + gt_grid_coords[:, 1]
                    gt_fallback_mask = torch.ones(
                        len(gt_centers), dtype=torch.bool, device=device)
                    for key in torch.unique(stage1_keys):
                        gt_fallback_mask &= gt_keys != key

                    if gt_fallback_mask.any():
                        centers = torch.cat([centers, gt_centers[gt_fallback_mask]], dim=0)
            elif gt_centers is not None:
                centers = gt_centers
            else:
                continue
            
            if len(centers) == 0:
                continue
            
            # Feature Crop (使用 ROIAlign)
            cropped_features, valid_mask = self._feature_crop(img_features, centers, (H, W))
            
            if len(valid_mask) == 0:
                continue
            
            valid_img_count += 1
            
            # 累积各层的 cropped features
            for level_idx in range(len(cropped_features)):
                all_cropped_features[level_idx].append(cropped_features[level_idx])
            
            # 计算 crop 左上角坐标并准备 GT
            crop_coords = self._get_crop_coords(centers)
            
            for crop_idx in range(len(centers)):
                local_bboxes, local_labels = self._transform_gt_to_local(
                    gt_instances.bboxes, 
                    gt_instances.labels,
                    crop_coords[crop_idx]
                )
                
                crop_sample = DetDataSample()
                crop_sample.set_metainfo({
                    'img_shape': (self.crop_size, self.crop_size),
                    'ori_shape': (self.crop_size, self.crop_size),
                    'scale_factor': (1.0, 1.0),
                    'pad_shape': (self.crop_size, self.crop_size),
                })
                
                local_gt = InstanceData()
                local_gt.bboxes = local_bboxes
                local_gt.labels = local_labels
                crop_sample.gt_instances = local_gt
                
                all_crop_data_samples.append(crop_sample)
        
        # 统一处理所有 crops（保证 DDP 同步）
        # 关键：FCOSHead.loss 内部会执行 dist.all_reduce（reduce_mean）。
        # 若仅部分 rank 进入该分支，会触发 collective mismatch。
        local_has_stage2 = 1 if len(all_crop_data_samples) > 0 else 0
        if dist.is_available() and dist.is_initialized():
            has_tensor = torch.tensor([local_has_stage2], dtype=torch.int64, device=device)
            dist.all_reduce(has_tensor, op=dist.ReduceOp.SUM)
            run_stage2 = (has_tensor.item() == dist.get_world_size())
        else:
            run_stage2 = (local_has_stage2 == 1)

        if run_stage2:
            # 合并所有 crops 的特征
            merged_features = tuple(
                torch.cat(level_crops, dim=0) if len(level_crops) > 0 
                else torch.empty(0, features[i].shape[1], 
                                self._get_feature_crop_size(i),
                                self._get_feature_crop_size(i), device=device)
                for i, level_crops in enumerate(all_cropped_features)
            )
            
            # 一次性通过 Local FPN（保证 DDP 同步）
            fpn_features = self.neck(merged_features)
            
            # 一次性计算 Stage 2 损失（保证 DDP 同步）
            stage2_loss = self.bbox_head.loss(fpn_features, all_crop_data_samples)
            for k, v in stage2_loss.items():
                losses[f'fine_{k}'] = v
        
        return losses
    
    def predict(self, batch_inputs: torch.Tensor,
                batch_data_samples: SampleList,
                rescale: bool = True) -> SampleList:
        """推理接口
        
        执行完整的共享 Backbone 推理流程：
        1. 共享 Backbone 提取 C2-C5
        2. Stage 1: Heatmap 筛选
        3. Feature Crop
        4. Local FPN
        5. Stage 2: FCOS 检测
        6. 坐标还原
        
        Args:
            batch_inputs: 输入图像 (B, 3, H, W)
            batch_data_samples: 数据样本列表
            rescale: 是否缩放回原图尺寸
            
        Returns:
            更新后的数据样本列表
        """
        def _empty_pred(device: torch.device) -> InstanceData:
            empty_result = InstanceData()
            empty_result.bboxes = torch.empty((0, 4), device=device)
            empty_result.scores = torch.empty((0,), device=device)
            empty_result.labels = torch.empty((0,), dtype=torch.long, device=device)
            return empty_result

        B = batch_inputs.shape[0]

        # --- Phase 1: AsyncDet Backbone (batched) ---
        features = self.extract_feat(batch_inputs)  # (C2, C3, C4, C5)

        # --- Phase 2: Stage 1 Screening (batched) ---
        c5_feat = (features[-1],)
        cls_score, offset_pred = self.screen_head(c5_feat)
        heatmap = cls_score.sigmoid()
        use_offset_head = getattr(self.screen_head, 'use_offset_head', True)

        results: SampleList = []

        # 后续 crop/FPN/FCOS 的 RoI 数量随图片变化，因此按图片循环处理
        for img_idx in range(B):
            data_sample = batch_data_samples[img_idx]
            img_inputs = batch_inputs[img_idx:img_idx + 1]
            _, _, H, W = img_inputs.shape

            img_features = tuple(feat[img_idx:img_idx + 1] for feat in features)
            img_heatmap = heatmap[img_idx:img_idx + 1]
            img_offset = offset_pred[img_idx:img_idx + 1] if (use_offset_head and offset_pred is not None) else None

            # 始终保留 Stage 1 概率图，供验证阶段二分类指标统计使用。
            stage1_map = img_heatmap[0].detach()
            if isinstance(data_sample, dict):
                data_sample['pred_cls_map'] = stage1_map
            else:
                data_sample.pred_cls_map = stage1_map

            # 获取 RoI 中心点 (使用预测的偏移修正)
            oracle_stage2 = bool(self.test_cfg.get('oracle_stage2', False)) if self.test_cfg else False
            if oracle_stage2:
                gt_instances = getattr(data_sample, 'gt_instances', None)
                oracle_mode = self.test_cfg.get('oracle_stage2_mode', 'gt_center')
                if gt_instances is None:
                    centers = None
                elif oracle_mode == 'gt_center':
                    centers = self._get_all_gt_centers(gt_instances)
                elif oracle_mode == 'stage1_gt_grid':
                    centers = self._get_stage1_centers_at_gt_grids(gt_instances, img_offset, (H, W))
                elif oracle_mode == 'stage1_filter_grid_center':
                    centers, _, _ = self._get_rois_from_heatmap(
                        img_heatmap, None, return_grid_coords=True)
                elif oracle_mode in ('stage1_filter_gt_center', 'stage1_recalled_gt_center'):
                    stage1_centers, _, stage1_grid_coords = self._get_rois_from_heatmap(
                        img_heatmap, img_offset, return_grid_coords=True)
                    centers = self._replace_stage1_hit_grids_with_gt_centers(
                        gt_instances,
                        stage1_centers,
                        stage1_grid_coords,
                        (H, W),
                        keep_fp=(oracle_mode == 'stage1_filter_gt_center'))
                else:
                    raise ValueError(f'Unsupported oracle_stage2_mode={oracle_mode}')
                confidences = None
                if centers is not None:
                    confidences = torch.ones(
                        centers.shape[0], dtype=img_heatmap.dtype, device=img_heatmap.device)
            else:
                centers, confidences = self._get_rois_from_heatmap(img_heatmap, img_offset)

            if centers is None:
                data_sample.pred_instances = _empty_pred(img_inputs.device)
                results.append(data_sample)
                continue

            # --- Phase 3: Feature Cropping (per-image) ---
            cropped_features, valid_mask = self._feature_crop(img_features, centers, (H, W))

            if len(valid_mask) == 0:
                data_sample.pred_instances = _empty_pred(img_inputs.device)
                results.append(data_sample)
                continue

            # 更新 centers/confidences 为有效的
            centers = centers[valid_mask]
            confidences = confidences[valid_mask]
            crop_coords = self._get_crop_coords(centers)

            # --- Phase 4: Local FPN ---
            fpn_features = self.neck(cropped_features)

            # --- Phase 5: Stage 2 Detection ---
            cls_scores, bbox_preds, centernesses = self.bbox_head(fpn_features)

            # 构造切片的 batch_img_metas
            num_crops = len(valid_mask)
            crop_data_samples = []
            for _ in range(num_crops):
                crop_sample = DetDataSample()
                crop_sample.set_metainfo({
                    'img_shape': (self.crop_size, self.crop_size),
                    'ori_shape': (self.crop_size, self.crop_size),
                    'scale_factor': (1.0, 1.0),
                    'pad_shape': (self.crop_size, self.crop_size),
                })
                crop_data_samples.append(crop_sample)

            batch_img_metas = [ds.metainfo for ds in crop_data_samples]

            results_list = self.bbox_head.predict_by_feat(
                cls_scores, bbox_preds, centernesses,
                batch_img_metas=batch_img_metas,
                rescale=False)

            # --- Phase 6: Coordinate Restore ---
            final_bboxes = []
            final_scores = []
            final_labels = []

            for crop_idx, result in enumerate(results_list):
                if len(result.bboxes) == 0:
                    continue

                bboxes = result.bboxes.clone()
                offset_x, offset_y = crop_coords[crop_idx]

                # 还原坐标
                bboxes[:, 0] += offset_x
                bboxes[:, 1] += offset_y
                bboxes[:, 2] += offset_x
                bboxes[:, 3] += offset_y

                # Stage 1 置信度加权
                stage1_conf = confidences[crop_idx]
                stage2_scores = result.scores
                weighted_scores = (stage1_conf ** self.score_alpha) * (stage2_scores ** self.score_beta)

                final_bboxes.append(bboxes)
                final_scores.append(weighted_scores)
                final_labels.append(result.labels)

            if len(final_bboxes) == 0:
                data_sample.pred_instances = _empty_pred(img_inputs.device)
                results.append(data_sample)
                continue

            final_bboxes = torch.cat(final_bboxes, dim=0)
            final_scores = torch.cat(final_scores, dim=0)
            final_labels = torch.cat(final_labels, dim=0)

            # Truncated NMS (per-image)
            nms_cfg = self.test_cfg.get('nms', dict(type='nms', iou_threshold=0.5)) if self.test_cfg else dict(type='nms', iou_threshold=0.5)
            iou_thr = nms_cfg.get('iou_threshold', 0.5)
            ioi_thr = self.test_cfg.get('ioi_threshold', 0.3) if self.test_cfg else 0.3
            ioo_thr = self.test_cfg.get('ioo_threshold', 0.3) if self.test_cfg else 0.3

            dets, keep = truncated_nms(
                final_bboxes.contiguous(),
                final_scores.contiguous(),
                iou_thr=iou_thr,
                ioi_thr=ioi_thr,
                ioo_thr=ioo_thr)
            final_labels = final_labels[keep]

            # Rescale (per-image)
            if rescale and 'scale_factor' in data_sample.metainfo:
                scale_factor = data_sample.metainfo['scale_factor']
                if isinstance(scale_factor, (list, tuple)):
                    scale_x, scale_y = scale_factor[0], scale_factor[1]
                else:
                    scale_x = scale_y = scale_factor
                dets[:, 0] /= scale_x
                dets[:, 2] /= scale_x
                dets[:, 1] /= scale_y
                dets[:, 3] /= scale_y

            pred_instances = InstanceData()
            pred_instances.bboxes = dets[:, :4]
            pred_instances.scores = dets[:, 4]
            pred_instances.labels = final_labels

            data_sample.pred_instances = pred_instances
            results.append(data_sample)

        return results
    
    def _forward(self, batch_inputs: torch.Tensor,
                 batch_data_samples: Optional[SampleList] = None):
        """网络前向传播 (用于 ONNX 导出)"""
        features = self.extract_feat(batch_inputs)
        c5_feat = (features[-1],)
        cls_score, offset_pred = self.screen_head(c5_feat)
        return cls_score, offset_pred
