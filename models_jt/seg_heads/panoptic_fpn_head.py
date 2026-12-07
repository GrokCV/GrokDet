"""Jittor semantic segmentation head matching ``models/seg_heads/panoptic_fpn_head.py``."""

import cv2
import jittor as jt
import numpy as np
from jittor import nn

from utils.builder import build_loss
from ..layers.conv_module import ConvModule
from ..ops.boxes import as_numpy, to_indices


class ConvUpsample(nn.Module):
    def __init__(self, level: int, in_channels: int, inner_channels: int,
                 conv_cfg=None, norm_cfg=None) -> None:
        super().__init__()
        self.upsample_count = level
        self.conv = nn.ModuleList([
            ConvModule(
                in_channels if i == 0 else inner_channels,
                inner_channels,
                3,
                padding=1,
                conv_cfg=conv_cfg,
                norm_cfg=norm_cfg)
            for i in range(max(1, level))
        ])

    def execute(self, feature: jt.Var) -> jt.Var:
        for i, layer in enumerate(self.conv):
            feature = layer(feature)
            if i < self.upsample_count:
                feature = nn.interpolate(
                    feature, scale_factor=2, mode='bilinear', align_corners=False)
        return feature


class PanopticFPNHead(nn.Module):
    """Multi-scale semantic branch for Panoptic FPN owning both ``loss`` and ``predict``."""

    def __init__(self,
                 num_stuff_classes: int,
                 num_things_classes: int,
                 in_channels: int,
                 inner_channels: int,
                 start_level: int,
                 end_level: int,
                 norm_cfg=None,
                 conv_cfg=None,
                 loss_seg=None,
                 **kwargs) -> None:
        super().__init__()
        self.num_things_classes = int(num_things_classes)
        self.num_stuff_classes = int(num_stuff_classes)
        loss_seg_cfg = dict(
            loss_seg or dict(type='CrossEntropyLoss', ignore_index=255, loss_weight=0.5))
        self.ignore_index = int(loss_seg_cfg.get('ignore_index', 255))
        self.loss_seg = build_loss(loss_seg_cfg)
        self.start_level = int(start_level)
        self.conv_upsample_layers = nn.ModuleList([
            ConvUpsample(
                level, in_channels, inner_channels,
                conv_cfg=conv_cfg, norm_cfg=norm_cfg)
            for level in range(start_level, end_level)
        ])
        self.conv_logits = nn.Conv2d(inner_channels, self.num_stuff_classes + 1, 1)

    def execute(self, features) -> jt.Var:
        maps = [
            layer(features[self.start_level + i])
            for i, layer in enumerate(self.conv_upsample_layers)
        ]
        return self.conv_logits(jt.stack(maps, dim=0).sum(dim=0))

    def loss(self, features, samples) -> dict:
        logits = self(features)
        height, width = logits.shape[-2:]
        targets = []
        for sample in samples:
            target = as_numpy(sample.gt_sem_seg.sem_seg)[0].astype(np.int32)
            pad_h, pad_w = sample.batch_input_shape
            target = np.pad(
                target,
                ((0, pad_h - target.shape[0]), (0, pad_w - target.shape[1])),
                constant_values=self.ignore_index)
            target = cv2.resize(target, (width, height), interpolation=cv2.INTER_NEAREST)
            things = target < self.num_things_classes
            stuff = (target >= self.num_things_classes) & (target < self.ignore_index)
            target[stuff] -= self.num_things_classes
            target[things] = self.num_stuff_classes
            targets.append(target)
        target = np.stack(targets)
        flattened = logits.transpose(0, 2, 3, 1).reshape(-1, logits.shape[1])
        loss_seg = self.loss_seg(
            flattened, to_indices(target.reshape(-1)), ignore_index=self.ignore_index)
        return dict(loss_seg=loss_seg)

    def predict(self, features, samples):
        scores = nn.interpolate(
            self(features), size=samples[0].batch_input_shape,
            mode='bilinear', align_corners=False)
        labels = []
        for i, sample in enumerate(samples):
            h, w = sample.img_shape[:2]
            restored = nn.interpolate(
                scores[i:i + 1, :, :h, :w],
                size=sample.ori_shape[:2], mode='bilinear',
                align_corners=False)[0]
            labels.append(jt.argmax(restored, dim=0)[0].stop_grad())
        return labels
