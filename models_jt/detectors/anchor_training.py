"""COCO anchor and proposal targets shared by the RPN and RetinaNet."""
import math

import jittor as jt
import numpy as np

from ..losses.cross_entropy_loss import CrossEntropyLoss
from ..losses.focal_loss import FocalLoss


def base_anchors(stride, scales):
    ratios = np.sqrt(np.asarray([0.5, 1., 2.], dtype=np.float32))[:, None]
    scales = np.asarray(scales, dtype=np.float32)[None, :]
    half_w = (stride / ratios * scales * 0.5).ravel()
    half_h = (stride * ratios * scales * 0.5).ravel()
    return np.stack([-half_w, -half_h, half_w, half_h], axis=1)


def grid_anchors(levels, first_stride, scales, pad_shape):
    """Return concatenated anchors and indices valid for this image's padding."""
    grids, valid = [], []
    for level, (logits, _) in enumerate(levels):
        stride = first_stride << level
        height, width = logits.shape[2:]
        y, x = np.indices((height, width), dtype=np.float32)
        shifts = np.stack([x, y, x, y], axis=-1).reshape(-1, 1, 4) * stride
        base = base_anchors(stride, scales)
        grids.append((shifts + base).reshape(-1, 4))
        flags = (x < math.ceil(pad_shape[1] / stride)) & (y < math.ceil(pad_shape[0] / stride))
        valid.append(np.repeat(flags.ravel(), len(base)))
    return np.concatenate(grids), np.flatnonzero(np.concatenate(valid))


def _overlap(boxes, areas, gt):
    wh = np.maximum(np.minimum(boxes[:, 2:], gt[2:]) - np.maximum(boxes[:, :2], gt[:2]), 0.)
    intersection = wh[:, 0] * wh[:, 1]
    union = areas + np.prod(gt[2:] - gt[:2]) - intersection
    return intersection / np.maximum(union, 1e-6)


def assign(boxes, gt_boxes, cfg):
    """MaxIoUAssigner: -1 ignored, 0 background, positive one-based GT index."""
    if not len(gt_boxes) or not len(boxes):
        return np.zeros(len(boxes), dtype=np.int32)
    areas = np.prod(np.maximum(boxes[:, 2:] - boxes[:, :2], 0.), axis=1)
    best = np.full(len(boxes), -1., np.float32)
    best_gt = np.zeros(len(boxes), np.int32)
    forced = []
    for i, gt in enumerate(gt_boxes):
        overlap = _overlap(boxes, areas, gt)
        better = overlap > best
        best[better], best_gt[better] = overlap[better], i + 1
        if cfg.get('match_low_quality', True) and overlap.max() >= cfg['min_pos_iou']:
            forced.append((i + 1, np.flatnonzero(overlap == overlap.max())))
    assigned = np.full(len(boxes), -1, np.int32)
    assigned[best < cfg['neg_iou_thr']] = 0
    pos = best >= cfg['pos_iou_thr']
    assigned[pos] = best_gt[pos]
    for i, indices in forced:
        assigned[indices] = i
    return assigned


def sample_indices(assigned, sampler):
    pos, neg = np.flatnonzero(assigned > 0), np.flatnonzero(assigned == 0)
    if sampler['type'] == 'RandomSampler':
        max_pos = int(sampler['num'] * sampler['pos_fraction'])
        if len(pos) > max_pos:
            pos = np.random.choice(pos, max_pos, replace=False)
        max_neg = sampler['num'] - len(pos)
        if len(neg) > max_neg:
            neg = np.random.choice(neg, max_neg, replace=False)
    return pos, neg


def encode(boxes, targets, stds):
    wh = boxes[:, 2:] - boxes[:, :2]
    target_wh = targets[:, 2:] - targets[:, :2]
    offset = ((targets[:, :2] + targets[:, 2:]) - (boxes[:, :2] + boxes[:, 2:])) / (2. * wh)
    scale = np.log(target_wh / wh)
    return np.concatenate([offset, scale], axis=1) / np.asarray(stds, dtype=np.float32)


def _flatten_image(levels, image, field, channels):
    return jt.concat([level[field][image].permute(1, 2, 0).reshape(-1, channels)
                      for level in levels], dim=0)


def dense_losses(levels, samples, cfg, *, rpn):
    scales = [8.] if rpn else [4 * 2 ** (i / 3.) for i in range(3)]
    num_classes = 1 if rpn else 80
    normalizer, classification, regression = 0, [], []
    cls_loss = CrossEntropyLoss(use_sigmoid=True) if rpn else FocalLoss()
    for i, sample in enumerate(samples):
        h, w = sample.img_shape[:2]
        pad = sample.get('pad_shape', (math.ceil(h / 32) * 32, math.ceil(w / 32) * 32))
        anchors, valid = grid_anchors(levels, 4 if rpn else 8, scales, pad)
        instances = sample.gt_instances
        gt = np.asarray(instances.bboxes, dtype=np.float32).reshape(-1, 4)
        assigned = assign(anchors[valid], gt, cfg['assigner'])
        pos, neg = sample_indices(assigned, cfg['sampler'])
        matched = assigned[pos] - 1
        labels = np.full(len(pos) + len(neg), 0 if rpn else num_classes, dtype=np.int32)
        labels[:len(pos)] = 1 if rpn else np.asarray(instances.labels)[matched]
        scores = _flatten_image(levels, i, 0, num_classes)
        deltas = _flatten_image(levels, i, 1, 4)
        selected = valid[np.concatenate([pos, neg])]
        classification.append(cls_loss(scores[jt.array(selected)], jt.array(labels), avg_factor=1.))
        normalizer += max(1, len(pos)) + (max(1, len(neg)) if rpn else 0)
        if len(pos):
            targets = encode(anchors[valid[pos]], gt[matched], (1., 1., 1., 1.))
            regression.append((deltas[jt.array(valid[pos])] - jt.array(targets)).abs().sum())
        else:
            regression.append(deltas.sum() * 0.)
    prefix = 'loss_rpn_' if rpn else 'loss_'
    return {prefix + 'cls': sum(classification) / normalizer,
            prefix + 'bbox': sum(regression) / normalizer}


def sample_rois(proposals, instances, cfg):
    gt = np.asarray(instances.bboxes, dtype=np.float32).reshape(-1, 4)
    assigned = assign(proposals, gt, cfg['assigner'])
    if cfg['sampler']['add_gt_as_proposals'] and len(gt):
        proposals = np.concatenate([gt, proposals])
        assigned = np.concatenate([np.arange(1, len(gt) + 1, dtype=np.int32), assigned])
    pos, neg = sample_indices(assigned, cfg['sampler'])
    selected = np.concatenate([pos, neg])
    labels = np.full(len(selected), 80, np.int32)
    matched = assigned[pos] - 1
    labels[:len(pos)] = np.asarray(instances.labels)[matched]
    targets = np.zeros((len(selected), 4), np.float32)
    targets[:len(pos)] = encode(proposals[pos], gt[matched], (0.1, 0.1, 0.2, 0.2))
    return proposals[selected], labels, targets
