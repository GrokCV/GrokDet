"""COCO R50-FPN RetinaNet and Faster R-CNN in Jittor."""

import math
from pathlib import Path
from runpy import run_path

import jittor as jt
from jittor import nn
import numpy as np

from backends.jittor_backend import JtBaseModel
from mmengine.structures import InstanceData

from ..backbones.resnet import ResNet
from ..necks.fpn import FPN
from ..ops.aligned_roi_pool import roi_align
from ..ops.nms import batched_nms
from .anchor_training import base_anchors, dense_losses, sample_rois


def _base_anchors(stride, scales):
    # MMDetection uses an origin-centred anchor and enumerates ratio then scale.
    return jt.array(base_anchors(stride, scales))


def _anchors_at(rows, width, stride, base):
    location = rows // base.shape[0]
    x = (location % width).float32() * stride
    y = (location // width).float32() * stride
    return base[rows % base.shape[0]] + jt.stack((x, y, x, y), dim=1)


def _decode(anchors, deltas, shape, xy_std=1., wh_std=1.):
    h, w = shape[:2]
    widths = anchors[:, 2] - anchors[:, 0]
    heights = anchors[:, 3] - anchors[:, 1]
    cx = (anchors[:, 2] + anchors[:, 0]) * 0.5 + deltas[:, 0] * xy_std * widths
    cy = (anchors[:, 3] + anchors[:, 1]) * 0.5 + deltas[:, 1] * xy_std * heights
    limit = abs(math.log(16 / 1000))
    hw = (deltas[:, 2] * wh_std).clamp(-limit, limit).exp() * widths * 0.5
    hh = (deltas[:, 3] * wh_std).clamp(-limit, limit).exp() * heights * 0.5
    return jt.stack(((cx - hw).clamp(0., float(w)), (cy - hh).clamp(0., float(h)),
                     (cx + hw).clamp(0., float(w)), (cy + hh).clamp(0., float(h))), dim=1)


def _empty():
    return np.empty((0, 4), np.float32), np.empty(0, np.float32), np.empty(0, np.int64)


def _detections(boxes, scores, labels):
    keep = batched_nms(boxes, scores, labels, 0.5, max_num=100)
    return boxes[keep].numpy(), scores[keep].numpy(), labels[keep].numpy().astype(np.int64)


class _ConvReLU(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv(256, 256, 3, padding=1)

    def execute(self, x):
        return nn.relu(self.conv(x))


class RetinaHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.cls_convs = nn.Sequential(*[_ConvReLU() for _ in range(4)])
        self.reg_convs = nn.Sequential(*[_ConvReLU() for _ in range(4)])
        self.retina_cls = nn.Conv(256, 9 * 80, 3, padding=1)
        self.retina_reg = nn.Conv(256, 9 * 4, 3, padding=1)

    def init_weights(self):
        for layer in self.modules():
            if isinstance(layer, nn.Conv):
                jt.init.gauss_(layer.weight, std=0.01)
                jt.init.constant_(layer.bias, 0.)
        jt.init.constant_(self.retina_cls.bias, math.log(0.01 / 0.99))

    def execute(self, feature):
        return (self.retina_cls(self.cls_convs(feature)),
                self.retina_reg(self.reg_convs(feature)))


def _check_config(actual, reference, name):
    """Check supplied options against the supported COCO configuration."""
    for key, value in actual.items():
        if key in ('init_cfg', 'frozen_stages', 'requires_grad'):
            continue
        expected = reference.get(key)
        if isinstance(value, dict) and isinstance(expected, dict):
            _check_config(value, expected, f'{name}.{key}')
        elif isinstance(value, (list, tuple)) and isinstance(expected, (list, tuple)):
            if tuple(value) != tuple(expected):
                raise ValueError(f'Unsupported {name}.{key}={value!r}, expected {expected!r}')
        elif key not in reference or value != expected:
            raise ValueError(f'Unsupported {name}.{key}={value!r}, expected {expected!r}')


class _AnchorDetector(JtBaseModel):
    def __init__(self, config_name, components, data_preprocessor, init_cfg):
        # Both backends share the same checked-in COCO model configurations.
        config_dir = Path(__file__).resolve().parents[2] / 'configs' / '_base_' / 'models'
        config = run_path(str(config_dir / config_name))['model']
        for name, supplied in components.items():
            if supplied is not None:
                _check_config(supplied, config[name], name)
        super().__init__(data_preprocessor=data_preprocessor or config['data_preprocessor'],
                         init_cfg=init_cfg)
        backbone = dict(config['backbone'], **(components.get('backbone') or {}))
        backbone.pop('type', None)
        self.backbone = ResNet(**backbone)
        self.train_cfg = config['train_cfg']
        self.neck = FPN(**{k: v for k, v in config['neck'].items() if k != 'type'})

    def forward(self, inputs, data_samples=None, mode='tensor'):
        if data_samples is None or inputs.shape[0] != len(data_samples):
            raise ValueError('Expected one data sample per image')
        if mode == 'loss':
            return self.loss(self.neck(self.backbone(inputs)), data_samples)
        if mode != 'predict':
            raise ValueError(f'Unsupported detector forward mode {mode!r}')
        for i, sample in enumerate(data_samples):
            boxes, scores, labels = self.predict_image(inputs[i:i + 1], sample.img_shape)
            scale = np.asarray(sample.scale_factor, dtype=np.float32).reshape(-1)
            if scale.size == 2:
                scale = np.tile(scale, 2)
            sample.pred_instances = InstanceData(bboxes=boxes / scale, scores=scores, labels=labels)
        return data_samples


class RetinaNet(_AnchorDetector):
    def __init__(self, backbone=None, neck=None, bbox_head=None, test_cfg=None,
                 train_cfg=None, data_preprocessor=None, init_cfg=None):
        super().__init__('retinanet_r50_fpn.py',
                         dict(backbone=backbone, neck=neck, bbox_head=bbox_head,
                              test_cfg=test_cfg, train_cfg=train_cfg),
                         data_preprocessor, init_cfg)
        self.bbox_head = RetinaHead()

    def loss(self, features, samples):
        levels = [self.bbox_head(feat) for feat in features]
        return dense_losses(levels, samples, self.train_cfg, rpn=False)

    def predict_image(self, inputs, img_shape):
        if inputs.shape[0] != 1:
            raise ValueError('predict_image expects one image')
        boxes, scores, labels = [], [], []
        scales = [4 * 2 ** (i / 3.) for i in range(3)]
        for level, feature in enumerate(self.neck(self.backbone(inputs))):
            stride = 8 << level
            logits, regression = self.bbox_head(feature)
            probabilities = logits.permute(0, 2, 3, 1).reshape(-1).sigmoid()
            indices = jt.where(probabilities > 0.05)[0]
            if not indices.numel():
                continue
            values = probabilities[indices]
            if indices.numel() > 1000:
                values, order = jt.topk(values, 1000)
                indices = indices[order]
            rows = indices // 80
            anchors = _anchors_at(rows, feature.shape[3], stride, _base_anchors(stride, scales))
            deltas = regression.permute(0, 2, 3, 1).reshape(-1, 4)[rows]
            boxes.append(_decode(anchors, deltas, img_shape))
            scores.append(values)
            labels.append(indices % 80)
        if not boxes:
            return _empty()
        b, s, c = jt.concat(boxes), jt.concat(scores), jt.concat(labels)
        valid = jt.where((b[:, 2] > b[:, 0]) & (b[:, 3] > b[:, 1]))[0]
        return _detections(b[valid], s[valid], c[valid]) if valid.numel() else _empty()


class RPNHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.rpn_conv = nn.Conv(256, 256, 3, padding=1)
        self.rpn_cls = nn.Conv(256, 3, 1)
        self.rpn_reg = nn.Conv(256, 12, 1)

    def init_weights(self):
        for layer in (self.rpn_conv, self.rpn_cls, self.rpn_reg):
            jt.init.gauss_(layer.weight, std=0.01)
            jt.init.constant_(layer.bias, 0.)

    def outputs(self, features):
        levels = []
        for feature in features:
            hidden = nn.relu(self.rpn_conv(feature))
            levels.append((self.rpn_cls(hidden), self.rpn_reg(hidden)))
        return levels

    def proposals(self, outputs, shape, image=0, nms_pre=1000):
        boxes, scores, levels = [], [], []
        for level, (cls, reg) in enumerate(outputs):
            stride = 4 << level
            logits = cls[image].detach().permute(1, 2, 0).reshape(-1)
            deltas = reg[image].detach().permute(1, 2, 0).reshape(-1, 4)
            values, rows = jt.topk(logits.sigmoid(), min(nms_pre, logits.numel()))
            anchors = _anchors_at(rows, cls.shape[3], stride, _base_anchors(stride, [8]))
            boxes.append(_decode(anchors, deltas[rows], shape))
            scores.append(values)
            levels.append(jt.ones_like(rows) * level)
        b, s, l = jt.concat(boxes), jt.concat(scores), jt.concat(levels)
        valid = jt.where((b[:, 2] > b[:, 0]) & (b[:, 3] > b[:, 1]))[0]
        if not valid.numel():
            return jt.zeros((0, 4), dtype='float32')
        b, s, l = b[valid], s[valid], l[valid]
        return b[batched_nms(b, s, l, 0.7, max_num=1000)]

    def execute(self, features, shape):
        return self.proposals(self.outputs(features), shape)


class Shared2FCBBoxHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.shared_fcs = nn.ModuleList([nn.Linear(256 * 49, 1024), nn.Linear(1024, 1024)])
        self.fc_cls = nn.Linear(1024, 81)
        self.fc_reg = nn.Linear(1024, 80 * 4)

    def execute(self, features):
        x = features.reshape(features.shape[0], -1)
        for layer in self.shared_fcs:
            x = nn.relu(layer(x))
        return self.fc_cls(x), self.fc_reg(x).reshape(-1, 80, 4)


class RoIHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.bbox_head = Shared2FCBBoxHead()

    def init_weights(self):
        for fc in self.bbox_head.shared_fcs:
            jt.init.xavier_uniform_(fc.weight)
            jt.init.constant_(fc.bias, 0.)
        for fc, std in ((self.bbox_head.fc_cls, 0.01), (self.bbox_head.fc_reg, 0.001)):
            jt.init.gauss_(fc.weight, std=std)
            jt.init.constant_(fc.bias, 0.)

    def pool(self, features, proposals):
        area = (proposals[:, 2] - proposals[:, 0]) * (proposals[:, 3] - proposals[:, 1])
        levels = ((area.sqrt() / 56. + 1e-6).log() / math.log(2.)).floor().clamp(0, 3)
        pooled, ordered = [], []
        for level, feature in enumerate(features[:4]):
            indices = jt.where(levels == level)[0]
            if indices.numel():
                boxes = proposals[indices]
                pooled.append(roi_align(feature, boxes / (4 << level)))
                ordered.append(indices)
        return jt.concat(pooled), jt.concat(ordered)

    def execute(self, features, proposals, shape):
        pooled, order = self.pool(features, proposals)
        logits, deltas = self.bbox_head(pooled)
        probabilities = nn.softmax(logits, dim=1)[:, :80]
        flat = jt.where(probabilities.reshape(-1) > 0.05)[0]
        if not flat.numel():
            return _empty()
        row, category = flat // 80, flat % 80
        boxes = _decode(proposals[order[row]], deltas.reshape(-1, 4)[flat], shape, 0.1, 0.2)
        return _detections(boxes, probabilities.reshape(-1)[flat], category)


class FasterRCNN(_AnchorDetector):
    def __init__(self, backbone=None, neck=None, rpn_head=None, roi_head=None, test_cfg=None,
                 train_cfg=None, data_preprocessor=None, init_cfg=None):
        super().__init__('faster-rcnn_r50_fpn.py',
                         dict(backbone=backbone, neck=neck, rpn_head=rpn_head, roi_head=roi_head,
                              test_cfg=test_cfg, train_cfg=train_cfg), data_preprocessor, init_cfg)
        self.rpn_head = RPNHead()
        self.roi_head = RoIHead()

    def loss(self, features, samples):
        outputs = self.rpn_head.outputs(features)
        losses = dense_losses(outputs, samples, self.train_cfg['rpn'], rpn=True)
        pooled, classes, targets = [], [], []
        for i, sample in enumerate(samples):
            proposals = self.rpn_head.proposals(outputs, sample.img_shape, i,
                                                self.train_cfg['rpn_proposal']['nms_pre'])
            boxes, labels, deltas = sample_rois(proposals.numpy(), sample.gt_instances,
                                               self.train_cfg['rcnn'])
            if len(boxes):
                feats = [f[i:i + 1] for f in features]
                roi_feats, order = self.roi_head.pool(feats, jt.array(boxes))
                pooled.append(roi_feats)
                classes.append(jt.array(labels)[order])
                targets.append(jt.array(deltas)[order])
        if not pooled:
            zero = sum(feat.sum() * 0. for feat in features)
            return dict(losses, loss_cls=zero, loss_bbox=zero)
        logits, deltas = self.roi_head.bbox_head(jt.concat(pooled))
        labels = jt.concat(classes)
        pos = jt.where(labels < 80)[0]
        losses['loss_cls'] = nn.cross_entropy_loss(logits, labels)
        losses['loss_bbox'] = ((deltas[pos, labels[pos]] - jt.concat(targets)[pos]).abs().sum()
                               / labels.numel()) if pos.numel() else deltas.sum() * 0.
        return losses

    def predict_image(self, inputs, img_shape):
        if inputs.shape[0] != 1:
            raise ValueError('predict_image expects one image')
        features = self.neck(self.backbone(inputs))
        proposals = self.rpn_head(features, img_shape)
        if not proposals.numel():
            return _empty()
        return self.roi_head(features, proposals, img_shape)
