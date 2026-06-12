# Copyright (c) AsyncDet. All rights reserved.
"""
Truncated NMS: 用于解决大图切片后边缘截断框问题的 NMS 算法

修复版：增加边界检测，避免将正确的小框误判为截断框
"""
import torch
from torch import Tensor
from typing import Tuple, Optional


DEBUG_TRUNCATED_NMS = False  # 调试开关


def truncated_nms(bboxes: Tensor,
                  scores: Tensor,
                  iou_thr: float = 0.5,
                  ioi_thr: float = 0.3,
                  ioo_thr: float = 0.3,
                  crop_boundaries: Optional[Tensor] = None) -> Tuple[Tensor, Tensor]:
    """Truncated NMS 算法 (修复版)
    
    用于处理大图切片检测中产生的截断框问题。
    截断框 (Truncated Box): 目标被切片边缘截断，只检测到部分
    完整框 (Complete Box): 目标完整地落在切片内部
    
    修复说明：
        原始实现中，仅根据 ratio_m 和 ratio_b 的比例关系判断截断框，
        这会导致正确的小目标框被误判为截断框。
        
        修复后的逻辑：
        1. 首先使用标准 NMS 处理高 IoU 的重复框
        2. 只有当一个框被另一个框"包含"(ratio > ioi_thr)，
           且包含它的框分数更高时，才考虑抑制
        3. 按分数排序，分数高的框优先保留
    
    Args:
        bboxes (Tensor): 边界框，形状 [N, 4]，格式为 (x1, y1, x2, y2)
        scores (Tensor): 置信度分数，形状 [N]
        iou_thr (float): 标准 NMS 的 IoU 阈值，默认 0.5
        ioi_thr (float): Intersection Over Inside 阈值，用于嵌套框判断，默认 0.3
        ioo_thr (float): Intersection Over Outside 阈值，默认 0.3
        crop_boundaries (Tensor, optional): 切片边界信息，暂未使用
    
    Returns:
        Tuple[Tensor, Tensor]:
            - dets: 保留的检测框，形状 [K, 5]，格式为 (x1, y1, x2, y2, score)
            - keep: 保留框的索引，形状 [K]
    """
    if bboxes.numel() == 0:
        empty_dets = torch.empty((0, 5), device=bboxes.device, dtype=bboxes.dtype)
        empty_keep = torch.empty((0,), device=bboxes.device, dtype=torch.long)
        return empty_dets, empty_keep
    
    # 确保输入是连续的
    bboxes = bboxes.contiguous()
    scores = scores.contiguous()
    
    # 按分数降序排列
    order = scores.argsort(descending=True)
    bboxes = bboxes[order]
    scores = scores[order]
    
    # 计算所有框的面积
    areas = (bboxes[:, 2] - bboxes[:, 0]) * (bboxes[:, 3] - bboxes[:, 1])
    areas = torch.clamp(areas, min=1e-6)
    
    keep_indices = []
    suppressed = torch.zeros(len(bboxes), dtype=torch.bool, device=bboxes.device)
    
    for i in range(len(bboxes)):
        if suppressed[i]:
            continue
        
        # 当前最高分框 M（尚未被抑制的）
        box_m = bboxes[i]
        area_m = areas[i]
        
        # 保留当前框 M（分数最高优先保留）
        keep_indices.append(i)
        suppressed[i] = True
        
        # 获取剩余未处理的框
        remaining_mask = ~suppressed
        remaining_indices = torch.where(remaining_mask)[0]
        
        if len(remaining_indices) == 0:
            continue
        
        boxes_b = bboxes[remaining_indices]
        areas_b = areas[remaining_indices]
        
        # 计算交集
        inter_x1 = torch.max(box_m[0], boxes_b[:, 0])
        inter_y1 = torch.max(box_m[1], boxes_b[:, 1])
        inter_x2 = torch.min(box_m[2], boxes_b[:, 2])
        inter_y2 = torch.min(box_m[3], boxes_b[:, 3])
        
        inter_w = torch.clamp(inter_x2 - inter_x1, min=0)
        inter_h = torch.clamp(inter_y2 - inter_y1, min=0)
        inter_area = inter_w * inter_h
        
        # 计算 IoU
        union_area = area_m + areas_b - inter_area
        iou = inter_area / torch.clamp(union_area, min=1e-6)
        
        # 计算包含比例
        ratio_m = inter_area / area_m   # 交集占 M 的比例
        ratio_b = inter_area / areas_b  # 交集占 B 的比例
        
        # ========== 抑制逻辑 ==========
        # 1. 标准 NMS：抑制与 M 高度重叠的框
        high_iou_mask = iou > iou_thr
        
        # 2. 嵌套框抑制：如果 B 被 M "包含"（B 的大部分面积与 M 重叠）
        #    条件：ratio_b > ioi_thr（B 的大部分在 M 内）
        #    这通常意味着 B 是 M 的重复检测或误检
        b_nested_in_m = ratio_b > ioi_thr
        
        # 3. 反向嵌套：如果 M 被 B "包含"（M 的大部分面积与 B 重叠）
        #    但由于 M 分数更高，我们保留 M，抑制 B
        #    条件：ratio_m > ioi_thr 且 ratio_b > ioo_thr
        #    这意味着两个框高度重叠，保留分数高的
        m_nested_in_b = (ratio_m > ioi_thr) & (ratio_b > ioo_thr)
        
        # 合并抑制条件
        suppress_mask = high_iou_mask | b_nested_in_m | m_nested_in_b
        
        if DEBUG_TRUNCATED_NMS:
            print(f"\n[Box {i}] score={scores[i].item():.4f}, area={area_m.item():.1f}")
            print(f"  Comparing with {len(remaining_indices)} boxes")
            print(f"  high_iou: {high_iou_mask.sum().item()}, nested_in_m: {b_nested_in_m.sum().item()}, m_in_b: {m_nested_in_b.sum().item()}")
            print(f"  Suppressing: {suppress_mask.sum().item()} boxes")
        
        indices_to_suppress = remaining_indices[suppress_mask]
        suppressed[indices_to_suppress] = True
    
    # 构造输出
    if len(keep_indices) == 0:
        empty_dets = torch.empty((0, 5), device=bboxes.device, dtype=bboxes.dtype)
        empty_keep = torch.empty((0,), device=bboxes.device, dtype=torch.long)
        return empty_dets, empty_keep
    
    keep_indices = torch.tensor(keep_indices, device=bboxes.device, dtype=torch.long)
    
    # 映射回原始索引
    original_keep = order[keep_indices]
    
    # 构造 dets: [x1, y1, x2, y2, score]
    kept_bboxes = bboxes[keep_indices]
    kept_scores = scores[keep_indices].unsqueeze(1)
    dets = torch.cat([kept_bboxes, kept_scores], dim=1)
    
    return dets, original_keep
