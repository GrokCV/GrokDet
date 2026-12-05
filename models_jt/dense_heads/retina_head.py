"""Anchor-based RetinaNet dense head in native Jittor."""

import math

import jittor as jt
from jittor import nn
import numpy as np
from mmengine.structures import InstanceData

from utils.builder import build_loss
from ..ops import batched_nms
from ..ops.boxes import (anchor_targets, as_numpy, cfg_get, decode_boxes,
                         flatten_levels, grid_priors, regression_loss,
                         resolve_anchor_scales, to_indices)


class _ConvBlock(nn.Module):
    """Conv(+Norm)+ReLU preserving MMDetection ConvModule state_dict key names."""

    def __init__(self, in_channels: int, out_channels: int, norm_cfg=None):
        super().__init__()
        use_bias = norm_cfg is None
        self.conv = nn.Conv(in_channels, out_channels, 3, padding=1, bias=use_bias)
        self.norm_name = None
        if norm_cfg is not None:
            norm_type = norm_cfg.get('type', 'GN')
            if norm_type == 'GN':
                self.gn = nn.GroupNorm(int(norm_cfg.get('num_groups', 32)), out_channels)
                self.norm_name = 'gn'
            elif norm_type == 'BN':
                self.bn = nn.BatchNorm(out_channels)
                self.norm_name = 'bn'
            else:
                raise ValueError(f'Unsupported norm_cfg type: {norm_type!r}')

    def execute(self, x: jt.Var) -> jt.Var:
        x = self.conv(x)
        if self.norm_name is not None:
            x = getattr(self, self.norm_name)(x)
        return nn.relu(x)


class RetinaHead(nn.Module):
    """RetinaNet head matching ``models/dense_heads/retina_head.py``."""

    def __init__(self,
                 num_classes: int,
                 in_channels: int,
                 stacked_convs: int = 4,
                 feat_channels: int = 256,
                 anchor_generator=None,
                 bbox_coder=None,
                 loss_cls=None,
                 loss_bbox=None,
                 norm_cfg=None,
                 **kwargs) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.in_channels = int(in_channels)
        self.feat_channels = int(feat_channels)
        self.stacked_convs = int(stacked_convs)

        anchor_generator = anchor_generator or dict(
            type='AnchorGenerator',
            octave_base_scale=4,
            scales_per_octave=3,
            ratios=[0.5, 1.0, 2.0],
            strides=[8, 16, 32, 64, 128])
        bbox_coder = bbox_coder or dict(
            type='DeltaXYWHBBoxCoder',
            target_means=[0.0, 0.0, 0.0, 0.0],
            target_stds=[1.0, 1.0, 1.0, 1.0])
        loss_cls = loss_cls or dict(
            type='FocalLoss', use_sigmoid=True, gamma=2.0, alpha=0.25, loss_weight=1.0)
        self.loss_bbox_cfg = loss_bbox or dict(type='L1Loss', loss_weight=1.0)

        self.ratios = list(anchor_generator['ratios'])
        self.scales = resolve_anchor_scales(anchor_generator)
        self.strides = list(anchor_generator['strides'])
        self.means = list(bbox_coder['target_means'])
        self.stds = list(bbox_coder['target_stds'])
        self.num_base_priors = len(self.ratios) * len(self.scales)

        self.cls_convs = nn.ModuleList([
            _ConvBlock(self.in_channels if i == 0 else self.feat_channels,
                       self.feat_channels, norm_cfg=norm_cfg)
            for i in range(self.stacked_convs)
        ])
        self.reg_convs = nn.ModuleList([
            _ConvBlock(self.in_channels if i == 0 else self.feat_channels,
                       self.feat_channels, norm_cfg=norm_cfg)
            for i in range(self.stacked_convs)
        ])
        head_in = self.feat_channels if self.stacked_convs > 0 else self.in_channels
        self.retina_cls = nn.Conv(head_in, self.num_base_priors * self.num_classes, 3, padding=1)
        self.retina_reg = nn.Conv(head_in, self.num_base_priors * 4, 3, padding=1)
        self.loss_cls = build_loss(loss_cls)

    def init_weights(self) -> None:
        for layer in self.modules():
            if isinstance(layer, nn.Conv):
                jt.init.gauss_(layer.weight, std=0.01)
                if layer.bias is not None:
                    jt.init.constant_(layer.bias, 0.0)
        jt.init.constant_(self.retina_cls.bias, math.log(0.01 / 0.99))

    def forward_single(self, feature: jt.Var):
        cls_feat = feature
        reg_feat = feature
        for conv in self.cls_convs:
            cls_feat = conv(cls_feat)
        for conv in self.reg_convs:
            reg_feat = conv(reg_feat)
        return self.retina_cls(cls_feat), self.retina_reg(reg_feat)

    def execute(self, features):
        return [self.forward_single(feat) for feat in features]

    def loss(self, levels, samples, train_cfg=None):
        if train_cfg is None:
            raise ValueError('RetinaHead training requires model.train_cfg')
        targets = [anchor_targets(self, levels, sample, train_cfg) for sample in samples]
        normalizer = max(1, sum(len(item[0]) for item in targets))
        cls_losses, reg_losses = [], []
        for image_index, (sample, target) in enumerate(zip(samples, targets)):
            positive, negative, matched, box_targets = target
            gt_labels = as_numpy(sample.gt_instances.labels).astype(np.int32)
            logits = flatten_levels(levels, image_index, 0, self.num_classes)
            deltas = flatten_levels(levels, image_index, 1, 4)
            selected = np.concatenate((positive, negative))
            if len(selected):
                labels = np.full(len(selected), self.num_classes, dtype=np.int32)
                if len(positive):
                    labels[:len(positive)] = gt_labels[matched]
                cls_losses.append(
                    self.loss_cls(logits[to_indices(selected)], to_indices(labels),
                                  avg_factor=normalizer))
            else:
                cls_losses.append(logits.sum() * 0.0)
            if len(positive):
                reg_losses.append(
                    regression_loss(deltas[to_indices(positive)], box_targets,
                                    self.loss_bbox_cfg, normalizer))
            else:
                reg_losses.append(deltas.sum() * 0.0)
        return dict(loss_cls=sum(cls_losses), loss_bbox=sum(reg_losses))

    def predict(self, levels, samples, test_cfg=None):
        score_thr = float(cfg_get(test_cfg, 'score_thr', 0.05))
        nms_pre = int(cfg_get(test_cfg, 'nms_pre', 1000))
        min_bbox_size = float(cfg_get(test_cfg, 'min_bbox_size', 0))
        max_per_img = int(cfg_get(test_cfg, 'max_per_img', 100))
        nms_cfg = cfg_get(test_cfg, 'nms', {})
        iou_threshold = float(cfg_get(nms_cfg, 'iou_threshold', 0.5))

        for image_index, sample in enumerate(samples):
            box_parts, score_parts, label_parts = [], [], []
            for (logits, regression), stride in zip(levels, self.strides):
                h, w = logits.shape[-2:]
                probs = logits[image_index].transpose(1, 2, 0).reshape(-1).sigmoid()
                candidates = jt.where(probs > score_thr)[0]
                if not candidates.numel():
                    continue
                scores = probs[candidates]
                if 0 < nms_pre < candidates.numel():
                    scores, order = jt.topk(scores, nms_pre)
                    candidates = candidates[order]
                anchor_idx = candidates // self.num_classes
                labels = candidates % self.num_classes
                priors = grid_priors(h, w, stride, stride, (0, 0), self.ratios, self.scales)
                deltas = regression[image_index].transpose(1, 2, 0).reshape(-1, 4)
                boxes = decode_boxes(priors[anchor_idx], deltas[anchor_idx],
                                     self.means, self.stds, sample.img_shape)
                widths = boxes[:, 2] - boxes[:, 0]
                heights = boxes[:, 3] - boxes[:, 1]
                valid = jt.where((widths > min_bbox_size) & (heights > min_bbox_size))[0]
                if not valid.numel():
                    continue
                box_parts.append(boxes[valid])
                score_parts.append(scores[valid])
                label_parts.append(labels[valid])

            if box_parts:
                boxes = jt.concat(box_parts, dim=0)
                scores = jt.concat(score_parts, dim=0)
                labels = jt.concat(label_parts, dim=0)
                keep = batched_nms(boxes, scores, labels, iou_threshold, max_num=max_per_img)
                scale = np.asarray(sample.scale_factor, dtype=np.float32).reshape(-1)
                if scale.size == 2:
                    scale = np.tile(scale, 2)
                pred_boxes = boxes[keep].numpy() / scale
                pred_scores = scores[keep].numpy()
                pred_labels = labels[keep].numpy().astype(np.int64)
            else:
                pred_boxes = np.empty((0, 4), dtype=np.float32)
                pred_scores = np.empty((0,), dtype=np.float32)
                pred_labels = np.empty((0,), dtype=np.int64)

            sample.pred_instances = InstanceData(
                bboxes=pred_boxes, scores=pred_scores, labels=pred_labels)
        return samples
