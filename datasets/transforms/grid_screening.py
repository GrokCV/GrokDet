import numpy as np
from mmcv.transforms import BaseTransform

class GridScreeningTargetGenerator(BaseTransform):
    """
    生成 Stage 1 的筛选标签。
    gt_cls_map:
        1: GT 中心所在 grid
        0: 背景 grid
       -1: ignore grid（非中心，但对应 crop 能覆盖 GT）
    """
    def __init__(self,
                 stride: int = 32,
                 shrink_ratio: float = 1.0,
                 mode: str = 'point',
                 radius: int = 1,
                 crop_size: int = 64,
                 ignore_cover_thr: float = 1.0):
        self.stride = stride
        self.shrink_ratio = shrink_ratio
        self.mode = mode
        self.radius = radius
        self.crop_size = int(crop_size)
        self.ignore_cover_thr = float(ignore_cover_thr)

        if self.mode not in ('point', 'square', 'point_ignore'):
            raise ValueError(
                f"Unsupported mode={self.mode}, expected one of: "
                "point|square|point_ignore")

    def _draw_square(self, heatmap: np.ndarray, cx: int, cy: int, radius: int, value: float = 1.0):
        h, w = heatmap.shape
        x0 = max(0, cx - radius)
        x1 = min(w - 1, cx + radius)
        y0 = max(0, cy - radius)
        y1 = min(h - 1, cy + radius)
        heatmap[y0:y1 + 1, x0:x1 + 1] = np.maximum(heatmap[y0:y1 + 1, x0:x1 + 1], value)

    def _mark_covering_crops_ignore(self,
                                    target_map: np.ndarray,
                                    bbox: np.ndarray,
                                    center_gx: int,
                                    center_gy: int):
        """Mark non-center grids whose inference crop covers the GT bbox."""
        h, w = target_map.shape
        x1, y1, x2, y2 = bbox.astype(np.float32).tolist()
        gt_w = max(0.0, x2 - x1)
        gt_h = max(0.0, y2 - y1)
        gt_area = gt_w * gt_h
        if gt_area <= 0:
            return

        half_crop = float(self.crop_size) * 0.5
        xs = (np.arange(w, dtype=np.float32) + 0.5) * float(self.stride)
        ys = (np.arange(h, dtype=np.float32) + 0.5) * float(self.stride)

        crop_x1 = xs - half_crop
        crop_x2 = xs + half_crop
        crop_y1 = ys - half_crop
        crop_y2 = ys + half_crop

        inter_w = np.maximum(0.0, np.minimum(crop_x2, x2) - np.maximum(crop_x1, x1))
        inter_h = np.maximum(0.0, np.minimum(crop_y2, y2) - np.maximum(crop_y1, y1))
        cover = np.outer(inter_h, inter_w) / gt_area
        ignore_mask = cover + 1e-6 >= self.ignore_cover_thr

        if 0 <= center_gx < w and 0 <= center_gy < h:
            ignore_mask[center_gy, center_gx] = False

        target_map[np.logical_and(ignore_mask, target_map < 1.0)] = -1.0

    @staticmethod
    def _to_numpy_bbox(bbox) -> np.ndarray:
        if hasattr(bbox, 'detach'):
            return bbox.detach().cpu().numpy().astype(np.float32)
        return np.asarray(bbox, dtype=np.float32)

    def transform(self, results: dict) -> dict:
        h, w = results['img_shape']
        gt_bboxes = results['gt_bboxes']

        # 初始化二分类 Map
        grid_h, grid_w = int(h / self.stride), int(w / self.stride)
        gt_cls_map = np.zeros((grid_h, grid_w), dtype=np.float32)
        center_grids = []

        for bbox in gt_bboxes.tensor:
            bbox_np = self._to_numpy_bbox(bbox)
            # 计算 bbox 中心点
            x_center = (bbox_np[0] + bbox_np[2]) / 2
            y_center = (bbox_np[1] + bbox_np[3]) / 2

            # 可选：缩小正样本区域（使中心更“严格”）
            if self.shrink_ratio != 1.0:
                # shrink_ratio 主要用于后续扩展为 bbox 区域时，这里保留接口以保持兼容
                x_center = x_center
                y_center = y_center

            # 映射到 Grid 坐标
            gx = int(x_center / self.stride)
            gy = int(y_center / self.stride)

            # 边界检查并赋值
            if 0 <= gx < grid_w and 0 <= gy < grid_h:
                if self.mode == 'point':
                    gt_cls_map[gy, gx] = 1.0
                elif self.mode == 'square':
                    self._draw_square(gt_cls_map, gx, gy, radius=self.radius, value=1.0)
                elif self.mode == 'point_ignore':
                    self._mark_covering_crops_ignore(gt_cls_map, bbox_np, gx, gy)
                    center_grids.append((gx, gy))

        for gx, gy in center_grids:
            gt_cls_map[gy, gx] = 1.0

        results['gt_cls_map'] = gt_cls_map

        # Keep gt_cls_map synchronized with any later geometric transforms
        # (e.g., RandomFlip) that operate on seg_fields.
        seg_fields = results.setdefault('seg_fields', [])
        if 'gt_cls_map' not in seg_fields:
            seg_fields.append('gt_cls_map')
        return results
