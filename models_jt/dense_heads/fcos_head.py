import math
import jittor as jt
from jittor import nn
import numpy as np

from utils.builder import build_loss
from ..layers.conv_module import ConvModule
from ..layers.scale import Scale
from .fcos_postprocess import predict as fcos_predict

INF = 1e8


def _grid(height, width, stride):
    y, x = np.indices((height, width), dtype=np.float32)
    return np.stack([x.ravel(), y.ravel()], 1) * stride + stride // 2


def _assign(points,
            limits,
            strides_per_point,
            instances,
            background,
            center_sampling: bool = False,
            center_sample_radius: float = 1.5,
            norm_on_bbox: bool = False):
    boxes = np.asarray(instances.bboxes, dtype=np.float32)
    labels = np.full(len(points), background, np.int32)
    targets = np.zeros((len(points), 4), np.float32)
    if len(boxes):
        xy = points[:, None, :]
        distances = np.concatenate([xy - boxes[:, :2], boxes[:, 2:] - xy],
                                   axis=2)
        longest = distances.max(2)
        if center_sampling:
            radius = center_sample_radius * strides_per_point[:, None]
            center_x = (boxes[:, 0] + boxes[:, 2]) * 0.5
            center_y = (boxes[:, 1] + boxes[:, 3]) * 0.5
            xmin = np.maximum(boxes[:, 0], center_x - radius)
            ymin = np.maximum(boxes[:, 1], center_y - radius)
            xmax = np.minimum(boxes[:, 2], center_x + radius)
            ymax = np.minimum(boxes[:, 3], center_y + radius)
            in_box = (
                (xy[:, :, 0] > xmin) & (xy[:, :, 0] < xmax) &
                (xy[:, :, 1] > ymin) & (xy[:, :, 1] < ymax))
        else:
            in_box = distances.min(2) > 0

        valid = in_box & (longest >= limits[:, :1]) & (longest <= limits[:, 1:])
        areas = np.prod(boxes[:, 2:] - boxes[:, :2], axis=1)
        index = np.where(valid, areas, np.inf).argmin(1)
        pos = np.where(valid.any(1))[0]
        labels[pos] = instances.labels[index[pos]]
        pos_targets = distances[pos, index[pos]]
        if norm_on_bbox:
            pos_targets = pos_targets / strides_per_point[pos, None]
        targets[pos] = pos_targets
    return labels, targets


class FCOSHead(nn.Module):
    """Anchor-free FCOS head matching ``models/dense_heads/fcos_head.py``."""

    def __init__(self,
                 num_classes: int,
                 in_channels: int,
                 stacked_convs: int = 4,
                 feat_channels: int = 256,
                 strides=(8, 16, 32, 64, 128),
                 regress_ranges=((-1, 64), (64, 128), (128, 256), (256, 512),
                                 (512, INF)),
                 center_sampling: bool = False,
                 center_sample_radius: float = 1.5,
                 norm_on_bbox: bool = False,
                 centerness_on_reg: bool = False,
                 conv_cfg=None,
                 norm_cfg=dict(type='GN', num_groups=32, requires_grad=True),
                 loss_cls=dict(
                     type='FocalLoss',
                     use_sigmoid=True,
                     gamma=2.0,
                     alpha=0.25,
                     loss_weight=1.0),
                 loss_bbox=dict(type='IoULoss', loss_weight=1.0),
                 loss_centerness=dict(
                     type='CrossEntropyLoss',
                     use_sigmoid=True,
                     loss_weight=1.0),
                 **kwargs) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.strides = list(strides)
        self.regress_ranges = [tuple(r) for r in regress_ranges]
        self.center_sampling = bool(center_sampling)
        self.center_sample_radius = float(center_sample_radius)
        self.norm_on_bbox = bool(norm_on_bbox)
        self.centerness_on_reg = bool(centerness_on_reg)

        self.cls_convs = nn.ModuleList([
            ConvModule(
                in_channels if i == 0 else feat_channels,
                feat_channels,
                3,
                stride=1,
                padding=1,
                conv_cfg=conv_cfg,
                norm_cfg=norm_cfg,
                bias=(norm_cfg is None))
            for i in range(stacked_convs)
        ])
        self.reg_convs = nn.ModuleList([
            ConvModule(
                in_channels if i == 0 else feat_channels,
                feat_channels,
                3,
                stride=1,
                padding=1,
                conv_cfg=conv_cfg,
                norm_cfg=norm_cfg,
                bias=(norm_cfg is None))
            for i in range(stacked_convs)
        ])
        self.conv_cls = nn.Conv2d(feat_channels, self.num_classes, 3, padding=1)
        self.conv_reg = nn.Conv2d(feat_channels, 4, 3, padding=1)
        self.conv_centerness = nn.Conv2d(feat_channels, 1, 3, padding=1)
        self.scales = nn.ModuleList([Scale(1.0) for _ in self.strides])

        self.loss_cls = build_loss(loss_cls)
        self.loss_bbox = build_loss(loss_bbox)
        self.loss_centerness = build_loss(loss_centerness)

        self.init_weights()

    def init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                jt.init.gauss_(module.weight, std=0.01)
                if module.bias is not None:
                    jt.init.constant_(module.bias, 0.0)
        jt.init.constant_(self.conv_cls.bias, math.log(0.01 / 0.99))

    def execute(self, features):
        levels = []
        for x, scale in zip(features, self.scales):
            cls_feat = x
            reg_feat = x
            for cls_layer in self.cls_convs:
                cls_feat = cls_layer(cls_feat)
            for reg_layer in self.reg_convs:
                reg_feat = reg_layer(reg_feat)
            reg_raw = scale(self.conv_reg(reg_feat))
            if self.norm_on_bbox:
                reg_out = nn.relu(reg_raw)
            else:
                # Clamp exponent to prevent inf/NaN overflow in early training.
                reg_out = reg_raw.clamp(-20.0, 20.0).exp()
            center_feat = reg_feat if self.centerness_on_reg else cls_feat
            levels.append(
                (self.conv_cls(cls_feat), reg_out, self.conv_centerness(center_feat)))
        return levels

    def loss(self, levels, samples, train_cfg=None):
        points, limits, strides_list = [], [], []
        for i, (cls, _, _) in enumerate(levels):
            pts = _grid(*cls.shape[2:], self.strides[i])
            points.append(pts)
            limits.append(np.tile(self.regress_ranges[i], (len(pts), 1)))
            strides_list.append(np.full(len(pts), self.strides[i], np.float32))
        points = np.concatenate(points)
        limits = np.concatenate(limits)
        strides_arr = np.concatenate(strides_list)

        labels, targets = zip(*(
            _assign(
                points,
                limits,
                strides_arr,
                s.gt_instances,
                self.num_classes,
                center_sampling=self.center_sampling,
                center_sample_radius=self.center_sample_radius,
                norm_on_bbox=self.norm_on_bbox) for s in samples))
        labels = np.concatenate(labels)

        def flatten_levels(field):
            parts = [
                x.transpose(0, 2, 3, 1).reshape(x.shape[0], -1, x.shape[1])
                for x in field
            ]
            return jt.concat(parts, dim=1).reshape(-1, field[0].shape[1])

        cls, reg, center = map(flatten_levels, zip(*levels))
        pos = np.flatnonzero(labels != self.num_classes)
        num_pos = max(1, len(pos))

        loss_cls = self.loss_cls(cls, jt.array(labels), avg_factor=num_pos)
        if len(pos):
            target = jt.array(np.concatenate(targets)[pos])
            idx = jt.array(pos.astype(np.int32))
            pred = reg[idx]
            a, b = target[:, :2], target[:, 2:]
            ratios = jt.minimum(a, b) / jt.maximum(a, b).maximum(1e-6)
            weight = (ratios[:, 0] * ratios[:, 1]).sqrt()
            loss_bbox = self.loss_bbox(
                pred,
                target,
                weight=weight,
                avg_factor=weight.sum().maximum(1e-6),
                ltrb=True)
            loss_centerness = self.loss_centerness(
                center[idx].reshape(-1), weight)
        else:
            loss_bbox = reg.sum() * 0
            loss_centerness = center.sum() * 0

        return dict(
            loss_cls=loss_cls,
            loss_bbox=loss_bbox,
            loss_centerness=loss_centerness)

    def predict(self, levels, samples, test_cfg):
        return fcos_predict(
            levels,
            samples,
            self.strides,
            test_cfg,
            norm_on_bbox=self.norm_on_bbox)
