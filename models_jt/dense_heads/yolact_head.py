"""Jittor inference for the YOLACT heads in models/dense_heads/yolact_head.py."""

import math

import jittor as jt
import numpy as np
from jittor import nn


class HeadConv(nn.Module):
    """Shared prediction convolution with the original checkpoint key names."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv(in_channels, out_channels, 3, padding=1)

    def execute(self, feature):
        return nn.relu(self.conv(feature))


def grid_priors(height, width, stride, base_size, center, ratios, scales):
    x_stride, y_stride = (stride, stride) if np.isscalar(stride) else stride
    ratios = np.sqrt(np.asarray(ratios, dtype=np.float32))[:, None]
    scales = np.asarray(scales, dtype=np.float32)[None, :]
    widths = (base_size / ratios * scales).ravel() * 0.5
    heights = (base_size * ratios * scales).ravel() * 0.5
    x, y = center
    anchors = np.stack([x - widths, y - heights, x + widths, y + heights], axis=1)
    rows, cols = np.indices((height, width), dtype=np.float32)
    x = cols.ravel() * x_stride
    y = rows.ravel() * y_stride
    shifts = np.stack([x, y, x, y], axis=1)
    return jt.array((anchors[None, :, :] + shifts[:, None, :]).reshape(-1, 4))


def decode_boxes(priors, deltas, means, stds, img_shape):
    deltas = deltas * jt.array(stds).float32() + jt.array(means).float32()
    sizes = priors[:, 2:] - priors[:, :2]
    centers = (priors[:, 2:] + priors[:, :2]) * 0.5
    predicted_centers = centers + deltas[:, :2] * sizes
    max_ratio = abs(math.log(16 / 1000))
    half_sizes = deltas[:, 2:].clamp(-max_ratio, max_ratio).exp() * sizes * 0.5
    lo, hi = predicted_centers - half_sizes, predicted_centers + half_sizes
    h, w = img_shape[:2]
    return jt.stack((lo[:, 0].clamp(0, w), lo[:, 1].clamp(0, h),
                     hi[:, 0].clamp(0, w), hi[:, 1].clamp(0, h)), dim=1)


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

    def __init__(self, num_classes, in_channels, feat_channels, num_head_convs,
                 num_protos, anchor_generator, bbox_coder, loss_cls=None,
                 loss_bbox=None, use_ohem=None):
        super().__init__()
        self.cls_channels = num_classes + 1
        self.num_protos = num_protos
        self.ratios = anchor_generator['ratios']
        num_scales = anchor_generator['scales_per_octave']
        self.scales = tuple(anchor_generator['octave_base_scale'] *
                            2 ** (i / num_scales) for i in range(num_scales))
        self.strides = anchor_generator['strides']
        self.base_sizes = anchor_generator['base_sizes']
        self.centers = anchor_generator['centers']
        self.means = bbox_coder['target_means']
        self.stds = bbox_coder['target_stds']
        num_anchors = len(self.ratios) * len(self.scales)
        layers = [HeadConv(in_channels if i == 0 else feat_channels, feat_channels)
                  for i in range(num_head_convs)]
        self.head_convs = nn.ModuleList(layers)
        self.conv_cls = nn.Conv(feat_channels, num_anchors * self.cls_channels, 3, padding=1)
        self.conv_reg = nn.Conv(feat_channels, num_anchors * 4, 3, padding=1)
        self.conv_coeff = nn.Conv(feat_channels, num_anchors * num_protos, 3, padding=1)

    def execute(self, features):
        predictions = []
        for feature in features:
            for conv in self.head_convs:
                feature = conv(feature)
            predictions.append((self.conv_cls(feature), self.conv_reg(feature),
                                self.conv_coeff(feature).tanh()))
        return predictions

    def predict(self, levels, sample, image_index, cfg):
        score_parts, delta_parts, coeff_parts, prior_parts = [], [], [], []
        for (logits, deltas, coeffs), stride, base_size, center in zip(
                levels, self.strides, self.base_sizes, self.centers):
            h, w = logits.shape[-2:]
            priors = grid_priors(h, w, stride, base_size, center, self.ratios, self.scales)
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
        boxes = decode_boxes(jt.concat(prior_parts), jt.concat(delta_parts),
                             self.means, self.stds, sample.img_shape)
        return fast_nms(boxes, jt.concat(score_parts), jt.concat(coeff_parts), cfg)
