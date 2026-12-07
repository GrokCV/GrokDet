"""Shared anchor generation, box coding, assignment, and sampling for Jittor."""

import math

import jittor as jt
import numpy as np


def cfg_get(cfg, key, default=None):
    """Read a key from either a plain dict or ConfigDict."""
    if cfg is None:
        return default
    if isinstance(cfg, dict):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


def as_numpy(value):
    """Convert a Jittor Var, Box wrapper, or sequence into a NumPy array."""
    if hasattr(value, 'tensor'):
        value = value.tensor
    return value.numpy() if hasattr(value, 'numpy') else np.asarray(value)


def to_indices(value):
    """Convert index arrays into a stop-grad int32 ``jt.Var``."""
    return jt.array(np.asarray(value, np.int32)).stop_grad()


def bbox_xyxy_to_cxcywh(boxes):
    """Convert ``(x1, y1, x2, y2)`` boxes to ``(cx, cy, w, h)``."""
    cxcy = (boxes[..., :2] + boxes[..., 2:]) * 0.5
    wh = boxes[..., 2:] - boxes[..., :2]
    if isinstance(boxes, jt.Var):
        return jt.concat((cxcy, wh), dim=-1)
    return np.concatenate((cxcy, wh), axis=-1)


def bbox_cxcywh_to_xyxy(boxes):
    """Convert ``(cx, cy, w, h)`` boxes to ``(x1, y1, x2, y2)``."""
    half = boxes[..., 2:] * 0.5
    corners = (boxes[..., :2] - half, boxes[..., :2] + half)
    if isinstance(boxes, jt.Var):
        return jt.concat(corners, dim=-1)
    return np.concatenate(corners, axis=-1)


def bbox_xyxy_to_cxcyah(boxes):
    """Convert ``(x1, y1, x2, y2)`` boxes to ``(cx, cy, aspect_ratio, h)``."""
    x1, y1, x2, y2 = np.split(boxes, 4, axis=-1)
    return np.concatenate(((x1 + x2) / 2, (y1 + y2) / 2,
                           (x2 - x1) / (y2 - y1), y2 - y1), axis=-1)


def bbox_cxcyah_to_xyxy(boxes):
    """Convert ``(cx, cy, aspect_ratio, h)`` boxes to ``(x1, y1, x2, y2)``."""
    cx, cy, a, h = np.split(boxes, 4, axis=-1)
    w = a * h
    return np.concatenate((cx - w / 2, cy - h / 2,
                           cx + w / 2, cy + h / 2), axis=-1)


def bbox_overlaps_jt(boxes1, boxes2) -> np.ndarray:
    """Compute pairwise IoU matrix in Jittor float32 and return a NumPy array."""
    if not len(boxes1) or not len(boxes2):
        return np.zeros((len(boxes1), len(boxes2)), dtype=np.float32)
    a = boxes1.float32() if isinstance(boxes1, jt.Var) else jt.array(boxes1).float32()
    b = boxes2.float32() if isinstance(boxes2, jt.Var) else jt.array(boxes2).float32()
    lt = jt.maximum(a[:, None, :2], b[None, :, :2])
    rb = jt.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = jt.maximum(rb - lt, 0)
    intersection = wh[:, :, 0] * wh[:, :, 1]
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = jt.maximum(area_a[:, None] + area_b[None, :] - intersection, 1e-6)
    return (intersection / union).numpy()


def resolve_anchor_scales(anchor_cfg):
    """Resolve ``scales`` from an MMDetection ``AnchorGenerator`` config dict."""
    if 'scales' in anchor_cfg and anchor_cfg['scales'] is not None:
        return list(anchor_cfg['scales'])
    octave_base_scale = float(anchor_cfg.get('octave_base_scale', 4))
    scales_per_octave = int(anchor_cfg.get('scales_per_octave', 3))
    return [
        octave_base_scale * (2.0 ** (i / scales_per_octave))
        for i in range(scales_per_octave)
    ]


def grid_priors(height, width, stride, base_size, center, ratios, scales):
    """Generate origin-centered anchor priors matching MMDet AnchorGenerator."""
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
    """Decode ``DeltaXYWHBBoxCoder`` predictions into clamped ``xyxy`` boxes."""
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


def encode_boxes(priors, targets, means, stds):
    """Encode target ``xyxy`` boxes relative to ``priors`` (DeltaXYWHBBoxCoder)."""
    prior_size = np.maximum(priors[:, 2:] - priors[:, :2], 1e-6)
    target_size = np.maximum(targets[:, 2:] - targets[:, :2], 1e-6)
    center_delta = ((targets[:, 2:] + targets[:, :2]) -
                    (priors[:, 2:] + priors[:, :2])) * 0.5 / prior_size
    deltas = np.concatenate((center_delta, np.log(target_size / prior_size)), axis=1)
    return ((deltas - np.asarray(means)) / np.asarray(stds)).astype(np.float32)


def box_overlaps(boxes, targets):
    """Compute pairwise IoU matrix between ``boxes (N, 4)`` and ``targets (M, 4)``."""
    left = np.maximum(boxes[:, None, :2], targets[None, :, :2])
    right = np.minimum(boxes[:, None, 2:], targets[None, :, 2:])
    extent = np.maximum(right - left, 0)
    intersection = extent[..., 0] * extent[..., 1]
    area = np.maximum(boxes[:, 2:] - boxes[:, :2], 0).prod(axis=1)
    target_area = np.maximum(targets[:, 2:] - targets[:, :2], 0).prod(axis=1)
    return intersection / np.maximum(area[:, None] + target_area - intersection, 1e-6)


def assign_boxes(boxes, targets, cfg):
    """MaxIoUAssigner: -1 ignored, 0 background, 1-based GT index."""
    if cfg.get('type', 'MaxIoUAssigner') != 'MaxIoUAssigner':
        raise NotImplementedError(f'Unsupported Jittor assigner: {cfg.get("type")}')
    if cfg.get('ignore_iof_thr', -1) > 0:
        raise NotImplementedError('Positive ignore_iof_thr is not supported')
    assigned = np.full(len(boxes), -1, np.int32)
    if not len(targets):
        assigned[:] = 0
        return assigned
    if not len(boxes):
        return assigned
    ious = box_overlaps(boxes, targets)
    matched = ious.argmax(axis=1)
    highest = ious[np.arange(len(boxes)), matched]
    negative = cfg.get('neg_iou_thr', 0.5)
    if isinstance(negative, (list, tuple)):
        assigned[(highest >= negative[0]) & (highest < negative[1])] = 0
    else:
        assigned[highest < negative] = 0
    positive = highest >= cfg.get('pos_iou_thr', 0.5)
    assigned[positive] = matched[positive] + 1
    if cfg.get('match_low_quality', True):
        best = ious.max(axis=0)
        for index in np.flatnonzero(best >= cfg.get('min_pos_iou', 0)):
            candidates = (np.flatnonzero(ious[:, index] == best[index])
                          if cfg.get('gt_max_assign_all', True) else
                          np.array([ious[:, index].argmax()]))
            assigned[candidates] = index + 1
    return assigned


def sample_indices(assigned, cfg):
    """Sample positive and negative indices via RandomSampler or PseudoSampler."""
    positive = np.flatnonzero(assigned > 0)
    negative = np.flatnonzero(assigned == 0)
    sample_type = cfg.get('type', 'RandomSampler')
    if sample_type == 'PseudoSampler':
        return positive, negative
    if sample_type != 'RandomSampler':
        raise NotImplementedError(f'Unsupported Jittor sampler: {sample_type}')
    positive_count = min(len(positive), int(cfg['num'] * cfg['pos_fraction']))
    positive = np.random.choice(positive, positive_count, replace=False)
    negative_count = cfg['num'] - positive_count
    if cfg.get('neg_pos_ub', -1) >= 0:
        negative_count = min(negative_count, int(cfg['neg_pos_ub'] * max(1, positive_count)))
    negative = np.random.choice(negative, min(len(negative), negative_count), replace=False)
    return positive, negative


def regression_loss(prediction, target, cfg, average):
    """Compute L1Loss or SmoothL1Loss normalized by ``average``."""
    delta = (prediction - jt.array(target).stop_grad()).abs()
    loss_type = cfg.get('type', 'L1Loss')
    if loss_type == 'SmoothL1Loss':
        beta = cfg.get('beta', 1.0)
        if beta > 0:
            delta = jt.where(delta < beta, 0.5 * delta.sqr() / beta, delta - 0.5 * beta)
    elif loss_type != 'L1Loss':
        raise NotImplementedError(f'Unsupported Jittor regression loss: {loss_type}')
    return delta.sum() * cfg.get('loss_weight', 1.0) / max(1, average)


def flatten_levels(outputs, image_index, field, channels):
    """Flatten multi-level ``(B, C, H, W)`` head outputs for one image into ``(N, channels)``."""
    return jt.concat([
        output[field][image_index].transpose(1, 2, 0).reshape(-1, channels)
        for output in outputs
    ], dim=0)


def anchor_targets(head, outputs, sample, cfg, yolact=False):
    """Assign multi-level anchor priors to GT boxes and encode positive targets."""
    priors, flags = [], []
    h, w = sample.img_shape[:2]
    default_pad = sample.get('batch_input_shape', (math.ceil(h / 32) * 32, math.ceil(w / 32) * 32))
    pad_height, pad_width = sample.get('pad_shape', default_pad)
    for level, output in enumerate(outputs):
        height, width = output[0].shape[-2:]
        stride = head.strides[level]
        base_size = head.base_sizes[level] if yolact else stride
        center = head.centers[level] if yolact else (0, 0)
        priors.append(grid_priors(height, width, stride, base_size, center,
                                  head.ratios, head.scales).numpy())
        ys, xs = np.mgrid[:height, :width]
        valid = (ys < np.ceil(pad_height / stride)) & (xs < np.ceil(pad_width / stride))
        flags.append(np.repeat(valid.reshape(-1), len(head.ratios) * len(head.scales)))
    priors = np.concatenate(priors)
    boxes = as_numpy(sample.gt_instances.bboxes).astype(np.float32).reshape(-1, 4)
    valid = np.concatenate(flags)
    border = cfg.get('allowed_border', -1)
    if border >= 0:
        valid &= ((priors[:, 0] >= -border) & (priors[:, 1] >= -border) &
                  (priors[:, 2] < w + border) & (priors[:, 3] < h + border))
    assigned = np.full(len(priors), -1, np.int32)
    assigned[valid] = assign_boxes(priors[valid], boxes, cfg['assigner'])
    positive, negative = sample_indices(assigned, cfg['sampler'])
    matched = assigned[positive] - 1
    if len(positive):
        target = encode_boxes(priors[positive], boxes[matched], head.means, head.stds)
    else:
        target = np.empty((0, 4), dtype=np.float32)
    return positive, negative, matched, target
