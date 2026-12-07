"""Jittor YOLACT bbox/coeff head matching ``models/dense_heads/yolact_head.py``."""

import jittor as jt
import numpy as np
from jittor import nn

from utils.builder import build_loss, build_taskutils
from ..layers.conv_module import ConvModule
from ..ops.boxes import anchor_targets, as_numpy, flatten_levels, to_indices


def fast_nms(boxes, scores, coeffs, cfg):
    """Suppress each class using IoU with all higher-scoring candidates."""
    foreground = scores[:, :-1].transpose(1, 0)
    top_scores, indices = jt.topk(
        foreground, min(cfg['top_k'], foreground.shape[1]), dim=1)
    selected = boxes[indices.reshape(-1)].reshape(*indices.shape, 4)
    lt = jt.maximum(selected[:, :, None, :2], selected[:, None, :, :2])
    rb = jt.minimum(selected[:, :, None, 2:], selected[:, None, :, 2:])
    intersection_wh = (rb - lt).maximum(0)
    intersection = intersection_wh[..., 0] * intersection_wh[..., 1]
    wh = selected[..., 2:] - selected[..., :2]
    area = wh[..., 0] * wh[..., 1]
    union = area[:, :, None] + area[:, None, :] - intersection
    iou = intersection / union.maximum(1e-6)
    ranks = jt.arange(indices.shape[1])
    above_diagonal = ranks[:, None] < ranks[None, :]
    max_iou = (iou * above_diagonal).max(dim=1)
    keep = jt.where(((max_iou <= cfg['iou_thr']) &
                     (top_scores > cfg['score_thr'])).reshape(-1))[0]
    if not keep.numel():
        return boxes[:0], scores[:0, 0], jt.zeros((0,), dtype='int32'), coeffs[:0]

    limit = cfg['max_per_img']
    count = min(limit, keep.numel()) if limit > 0 else keep.numel()
    sorted_scores, order = jt.topk(top_scores.reshape(-1)[keep], count)
    keep = keep[order]
    anchor_indices = indices.reshape(-1)[keep]
    return boxes[anchor_indices], sorted_scores, keep // indices.shape[1], coeffs[anchor_indices]


class YOLACTHead(nn.Module):
    """Predict class logits, box offsets and prototype coefficients per anchor."""

    def __init__(self,
                 num_classes: int,
                 in_channels: int,
                 feat_channels: int,
                 num_head_convs: int,
                 num_protos: int,
                 anchor_generator: dict,
                 bbox_coder: dict,
                 loss_cls=None,
                 loss_bbox=None,
                 use_ohem=None,
                 **kwargs) -> None:
        super().__init__()
        self.prior_generator = build_taskutils(anchor_generator)
        self.bbox_coder = build_taskutils(bbox_coder)
        self.loss_bbox = build_loss(
            loss_bbox or dict(type='SmoothL1Loss', beta=1.0, loss_weight=1.5))

        self.cls_channels = int(num_classes) + 1
        self.num_protos = int(num_protos)
        self.ratios = self.prior_generator.ratios
        self.scales = self.prior_generator.scales
        self.strides = self.prior_generator.strides
        self.base_sizes = self.prior_generator.base_sizes
        self.centers = self.prior_generator.centers
        self.means = self.bbox_coder.means
        self.stds = self.bbox_coder.stds

        num_anchors = len(self.ratios) * len(self.scales)
        self.head_convs = nn.ModuleList([
            ConvModule(
                in_channels if i == 0 else feat_channels,
                feat_channels,
                3,
                padding=1)
            for i in range(num_head_convs)
        ])
        self.conv_cls = nn.Conv2d(feat_channels, num_anchors * self.cls_channels, 3, padding=1)
        self.conv_reg = nn.Conv2d(feat_channels, num_anchors * 4, 3, padding=1)
        self.conv_coeff = nn.Conv2d(feat_channels, num_anchors * self.num_protos, 3, padding=1)

    def execute(self, features):
        predictions = []
        for feature in features:
            for conv in self.head_convs:
                feature = conv(feature)
            predictions.append((
                self.conv_cls(feature),
                self.conv_reg(feature),
                self.conv_coeff(feature).tanh()))
        return predictions

    def loss(self, levels, samples, train_cfg):
        targets = [
            anchor_targets(self, levels, sample, train_cfg, yolact=True)
            for sample in samples
        ]
        normalizer = sum(max(1, len(target[0])) for target in targets)
        losses = dict(loss_cls=0, loss_bbox=0)
        for image_index, (sample, target) in enumerate(zip(samples, targets)):
            positive, negative, matched, box_targets = target
            classes = as_numpy(sample.gt_instances.labels).astype(np.int32)
            logits = flatten_levels(levels, image_index, 0, self.cls_channels)
            deltas = flatten_levels(levels, image_index, 1, 4)
            labels = np.full(logits.shape[0], self.cls_channels - 1, np.int32)
            labels[positive] = classes[matched]
            per_anchor = nn.cross_entropy_loss(logits, to_indices(labels), reduction='none')
            negative_count = min(
                len(negative),
                train_cfg.get('neg_pos_ratio', 3) * len(positive)
                if len(positive) else len(negative))
            negative_loss = (
                jt.topk(per_anchor[to_indices(negative)], negative_count)[0].sum()
                if negative_count else logits.sum() * 0)
            losses['loss_cls'] = losses['loss_cls'] + (
                per_anchor[to_indices(positive)].sum() + negative_loss) / normalizer
            if len(positive):
                losses['loss_bbox'] = losses['loss_bbox'] + self.loss_bbox(
                    deltas[to_indices(positive)],
                    jt.array(box_targets).stop_grad(),
                    avg_factor=normalizer)
            else:
                losses['loss_bbox'] = losses['loss_bbox'] + deltas.sum() * 0
        return losses, targets

    def predict(self, levels, sample, image_index, cfg):
        score_parts, delta_parts, coeff_parts, prior_parts = [], [], [], []
        for level, (logits, deltas, coeffs) in enumerate(levels):
            h, w = logits.shape[-2:]
            priors = self.prior_generator.single_level_grid_priors((h, w), level)
            logits = logits[image_index].transpose(1, 2, 0).reshape(-1, self.cls_channels)
            scores = nn.softmax(logits, dim=1)
            deltas = deltas[image_index].transpose(1, 2, 0).reshape(-1, 4)
            coeffs = coeffs[image_index].transpose(1, 2, 0).reshape(-1, self.num_protos)
            nms_pre = cfg['nms_pre']
            if 0 < nms_pre < scores.shape[0]:
                _, indices = jt.topk(scores[:, :-1].max(dim=1), nms_pre)
                priors, scores = priors[indices], scores[indices]
                deltas, coeffs = deltas[indices], coeffs[indices]
            prior_parts.append(priors)
            score_parts.append(scores)
            delta_parts.append(deltas)
            coeff_parts.append(coeffs)
        boxes = self.bbox_coder.decode(
            jt.concat(prior_parts), jt.concat(delta_parts), max_shape=sample.img_shape)
        return fast_nms(boxes, jt.concat(score_parts), jt.concat(coeff_parts), cfg)
