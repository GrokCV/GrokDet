import math
import numpy as np
import jittor as jt
from jittor import nn
from ..options import require_options


def tower(channels, features, count):
    layers = []
    for i in range(count):
        layers.extend([
            nn.Conv(channels if i == 0 else features,
                    features,
                    3,
                    padding=1,
                    bias=False),
            nn.GroupNorm(32, features),
            nn.ReLU()
        ])
    return nn.Sequential(*layers)


def grid(height, width, stride):
    y, x = np.indices((height, width), dtype=np.float32)
    return np.stack([x.ravel(), y.ravel()], 1) * stride + stride // 2


def assign(points, limits, instances, background):
    boxes = np.asarray(instances.bboxes)
    labels = np.full(len(points), background, np.int32)
    targets = np.zeros((len(points), 4), np.float32)
    if len(boxes):
        xy = points[:, None, :]
        distances = np.concatenate([xy - boxes[:, :2], boxes[:, 2:] - xy],
                                   axis=2)
        longest = distances.max(2)
        valid = (distances.min(2)
                 > 0) & (longest >= limits[:, :1]) & (longest <= limits[:, 1:])
        areas = np.prod(boxes[:, 2:] - boxes[:, :2], axis=1)
        index = np.where(valid, areas, np.inf).argmin(1)
        pos = np.where(valid.any(1))[0]
        labels[pos] = instances.labels[index[pos]]
        targets[pos] = distances[pos, index[pos]]
    return labels, targets


def logistic_loss(logits, target):
    shift = (-logits).maximum(0)
    return (1 - target) * logits + shift + ((-shift).exp() +
                                            (-logits - shift).exp()).log()


class FCOSHead(nn.Module):

    def __init__(self, num_classes, in_channels, stacked_convs,
                 feat_channels, strides, loss_cls, loss_bbox, loss_centerness):
        require_options(dict(strides=list(strides)),
                        dict(type='FCOSHead', strides=[8, 16, 32, 64, 128]))
        require_options(
            loss_cls,
            dict(type='FocalLoss',
                 use_sigmoid=True,
                 gamma=2.,
                 alpha=.25,
                 loss_weight=1.))
        require_options(loss_bbox, dict(type='IoULoss', loss_weight=1.))
        require_options(
            loss_centerness,
            dict(type='CrossEntropyLoss', use_sigmoid=True, loss_weight=1.))
        self.classes = num_classes
        self.strides = strides
        self.cls_tower = tower(in_channels, feat_channels, stacked_convs)
        self.reg_tower = tower(in_channels, feat_channels, stacked_convs)
        self.cls = nn.Conv(feat_channels, num_classes, 3, padding=1)
        self.reg = nn.Conv(feat_channels, 4, 3, padding=1)
        self.center = nn.Conv(feat_channels, 1, 3, padding=1)
        self.scales = jt.ones(len(strides))
        for module in self.modules():
            if isinstance(module, nn.Conv):
                jt.init.gauss_(module.weight, std=.01)
                if module.bias is not None:
                    jt.init.constant_(module.bias, 0.)
        jt.init.constant_(self.cls.bias, math.log(.01 / .99))

    def execute(self, features):
        levels = []
        for i, x in enumerate(features):
            cls = self.cls_tower(x)
            reg = self.reg(self.reg_tower(x)) * self.scales[i]
            levels.append((self.cls(cls), reg.exp(), self.center(cls)))
        return levels

    def loss(self, levels, samples):
        ranges = [-1, 64, 128, 256, 512, np.inf]
        points, limits = [], []
        for i, (cls, _, _) in enumerate(levels):
            points.append(grid(*cls.shape[2:], self.strides[i]))
            limits.append(np.tile(ranges[i:i + 2], (len(points[-1]), 1)))
        points, limits = np.concatenate(points), np.concatenate(limits)
        labels, targets = zip(
            *(assign(points, limits, s.gt_instances, self.classes)
              for s in samples))
        labels = np.concatenate(labels)

        def flatten_levels(field):
            # Match assignment order: image, pyramid level, row, column.
            parts = [
                x.transpose(0, 2, 3, 1).reshape(x.shape[0], -1, x.shape[1])
                for x in field
            ]
            return jt.concat(parts, dim=1).reshape(-1, field[0].shape[1])

        cls, reg, center = map(flatten_levels, zip(*levels))
        hot = (jt.array(labels)[:, None] == jt.arange(self.classes)).float32()
        prob = cls.sigmoid()
        error = hot * (1 - prob) + (1 - hot) * prob
        pos = np.flatnonzero(labels != self.classes)
        classification = (logistic_loss(cls, hot) * error**2 *
                          (.75 - .5 * hot)).sum() / max(1, len(pos))
        if len(pos):
            target = jt.array(np.concatenate(targets)[pos])
            idx = jt.array(pos.astype(np.int32))
            pred = reg[idx]

            def area(d):
                return (d[:, 0] + d[:, 2]) * (d[:, 1] + d[:, 3])

            inter = area(jt.minimum(pred, target))
            iou = inter / (area(pred) + area(target) - inter)
            a, b = target[:, :2], target[:, 2:]
            ratios = jt.minimum(a, b) / jt.maximum(a, b)
            weight = (ratios[:, 0] * ratios[:, 1]).sqrt()
            bbox = -(iou.maximum(1e-6).log() *
                     weight).sum() / weight.sum().maximum(1e-6)
            centerness = logistic_loss(center[idx].reshape(-1), weight).mean()
        else:
            bbox, centerness = reg.sum() * 0, center.sum() * 0
        return dict(loss_cls=classification,
                    loss_bbox=bbox,
                    loss_centerness=centerness)
