"""Training targets and differentiable losses for Jittor two-stage and segmentation models."""

import cv2
import jittor as jt
import numpy as np
from jittor import nn

from ..ops.boxes import (anchor_targets, as_numpy, assign_boxes, box_overlaps,
                         encode_boxes, flatten_levels, regression_loss,
                         sample_indices, to_indices)
from .focal_loss import _binary_cross_entropy_with_logits

# Compatibility aliases for shared box utilities.
overlaps = box_overlaps
indices = to_indices
flatten = flatten_levels


class _ProbabilityBCE(jt.Function):
    """Match PyTorch probability BCE at saturated mask probabilities."""

    def execute(self, prediction, target):
        self.prediction, self.target = prediction, target
        return -(target * prediction.log().maximum(-100) +
                 (1 - target) * (1 - prediction).log().maximum(-100))

    def grad(self, upstream):
        prediction, target = self.prediction, self.target
        denominator = (prediction * (1 - prediction)).maximum(1e-12)
        return upstream * (prediction - target) / denominator, None


def padded_masks(sample):
    masks = sample.gt_instances.masks.to_ndarray().astype(np.float32)
    height, width = sample.batch_input_shape
    return np.pad(masks, ((0, 0), (0, height - masks.shape[1]), (0, width - masks.shape[2])))


def yolact_loss(model, features, levels, prototypes, samples):
    cfg = model.train_cfg
    head = model.bbox_head
    targets = [anchor_targets(head, levels, sample, cfg, yolact=True) for sample in samples]
    normalizer = sum(max(1, len(target[0])) for target in targets)
    mask_normalizer = max(1, sum(min(len(target[0]), model.mask_head.max_masks_to_train)
                                 for target in targets))
    losses = dict(loss_cls=0, loss_bbox=0, loss_mask=0, loss_segm=0)
    for image_index, (sample, target) in enumerate(zip(samples, targets)):
        positive, negative, matched, box_targets = target
        classes = as_numpy(sample.gt_instances.labels).astype(np.int32)
        logits = flatten_levels(levels, image_index, 0, head.cls_channels)
        deltas = flatten_levels(levels, image_index, 1, 4)
        coefficients = flatten_levels(levels, image_index, 2, head.num_protos)
        labels = np.full(logits.shape[0], head.cls_channels - 1, np.int32)
        labels[positive] = classes[matched]
        per_anchor = nn.cross_entropy_loss(logits, to_indices(labels), reduction='none')
        negative_count = min(len(negative), cfg.get('neg_pos_ratio', 3) * len(positive)
                             if len(positive) else len(negative))
        negative_loss = (jt.topk(per_anchor[to_indices(negative)], negative_count)[0].sum()
                         if negative_count else logits.sum() * 0)
        losses['loss_cls'] += (per_anchor[to_indices(positive)].sum() + negative_loss) / normalizer
        if len(positive):
            losses['loss_bbox'] += regression_loss(deltas[to_indices(positive)], box_targets,
                                                   head.loss_bbox_cfg, normalizer)
        else:
            losses['loss_bbox'] += deltas.sum() * 0
        mask_losses = yolact_mask_loss(model.mask_head, features[0][image_index:image_index + 1],
                                       prototypes[image_index], coefficients, positive, matched,
                                       sample, mask_normalizer, len(samples))
        for name, value in mask_losses.items():
            losses[name] += value
    return losses


def yolact_mask_loss(head, feature, prototypes, coefficients, positive, matched,
                     sample, normalizer, batch_size):
    masks = padded_masks(sample)
    classes = as_numpy(sample.gt_instances.labels).astype(np.int32)
    height, width = prototypes.shape[-2:]
    resized = np.stack([cv2.resize(mask, (width, height), interpolation=cv2.INTER_LINEAR)
                        for mask in masks]) if len(masks) else np.empty((0, height, width))
    resized = (resized > 0.5).astype(np.float32)
    if head.segm_branch is not None and len(masks):
        semantic_logits = head.segm_branch.segm_conv(feature)[0]
        sem_h, sem_w = semantic_logits.shape[-2:]
        semantic_target = np.zeros(semantic_logits.shape, np.float32)
        for label, mask in zip(classes, masks):
            # Preserve the existing PyTorch YOLACT training target convention.
            target_mask = cv2.resize(mask, (sem_w, sem_h), interpolation=cv2.INTER_LINEAR) > 0.5
            semantic_target[label - 1] = np.maximum(semantic_target[label - 1], target_mask)
        loss_semantic = _binary_cross_entropy_with_logits(
            semantic_logits, jt.array(semantic_target).stop_grad()).sum() / (batch_size * sem_h * sem_w)
    else:
        loss_semantic = prototypes.sum() * 0
    if not len(positive):
        return dict(loss_mask=prototypes.sum() * 0 + coefficients.sum() * 0, loss_segm=loss_semantic)
    selection = (np.random.permutation(len(positive))[:head.max_masks_to_train]
                 if len(positive) > head.max_masks_to_train else np.arange(len(positive)))
    matched = matched[selection]
    coefficients = coefficients[to_indices(positive[selection])]
    predicted = jt.matmul(coefficients, prototypes.reshape(prototypes.shape[0], -1)).sigmoid()
    predicted = predicted.reshape(-1, height, width)
    boxes = as_numpy(sample.gt_instances.bboxes)[matched]
    img_h, img_w = sample.img_shape[:2]
    x1, x2 = boxes[:, 0] / img_w * width - 1, boxes[:, 2] / img_w * width + 1
    y1, y2 = boxes[:, 1] / img_h * height - 1, boxes[:, 3] / img_h * height + 1
    x, y = np.arange(width)[None, None, :], np.arange(height)[None, :, None]
    inside = ((x >= x1[:, None, None]) & (x < x2[:, None, None]) &
              (y >= y1[:, None, None]) & (y < y2[:, None, None]))
    cropped = predicted * jt.array(inside.astype(np.float32)).stop_grad()
    target = jt.array(resized[matched]).stop_grad()
    pixel_loss = _ProbabilityBCE.apply(cropped, target)
    relative_area = np.maximum((boxes[:, 2] - boxes[:, 0]) / img_w *
                               (boxes[:, 3] - boxes[:, 1]) / img_h, 1e-6)
    mask_loss = (pixel_loss.mean((1, 2)) / jt.array(relative_area)).sum()
    return dict(loss_mask=mask_loss * head.loss_mask_weight / normalizer,
                loss_segm=loss_semantic)


def two_stage_loss(model, features, samples):
    """Unified RPN + RoI training loss for Faster R-CNN, Mask R-CNN, and Panoptic FPN."""
    cfg = model.train_cfg
    head = model.rpn_head
    outputs = head(features)
    targets = [anchor_targets(head, outputs, sample, cfg['rpn']) for sample in samples]
    normalizer = sum(max(1, len(item[0])) + max(1, len(item[1])) for item in targets)
    cls_weight = float(getattr(head, 'loss_cls_cfg', {}).get('loss_weight', 1.0))
    losses = dict(loss_rpn_cls=0, loss_rpn_bbox=0)
    roi_losses = []
    for image_index, (sample, target) in enumerate(zip(samples, targets)):
        positive, negative, _, box_targets = target
        selected = np.concatenate((positive, negative))
        logits = flatten_levels(outputs, image_index, 0, 1).reshape(-1)
        deltas = flatten_levels(outputs, image_index, 1, 4)
        if len(selected):
            binary_target = jt.array(
                np.concatenate((np.ones(len(positive)), np.zeros(len(negative)))).astype(np.float32)
            ).stop_grad()
            losses['loss_rpn_cls'] += (
                _binary_cross_entropy_with_logits(logits[to_indices(selected)], binary_target).sum()
                * cls_weight / normalizer)
        else:
            losses['loss_rpn_cls'] += logits.sum() * 0
        if len(positive):
            losses['loss_rpn_bbox'] += regression_loss(deltas[to_indices(positive)], box_targets,
                                                       head.loss_bbox_cfg, normalizer)
        else:
            losses['loss_rpn_bbox'] += deltas.sum() * 0
        # Proposal selection is deliberately detached, as in the PyTorch path.
        with jt.no_grad():
            proposals = head.predict(outputs, image_index, sample.img_shape, cfg['rpn_proposal']).numpy()
        roi_losses.append(roi_loss(model.roi_head, features, proposals, sample, image_index, cfg['rcnn']))
    for name in roi_losses[0]:
        losses[name] = sum(item[name] for item in roi_losses) / len(samples)
    return losses


def crop_mask_targets(masks, boxes, matched, size):
    """Aligned adaptive average RoIAlign on constant ground-truth masks."""
    if not len(boxes):
        return np.empty((0, size, size), np.float32)
    targets = []
    height, width = masks.shape[-2:]
    for box, match in zip(boxes, matched):
        start_x, start_y, end_x, end_y = box - 0.5
        box_width, box_height = end_x - start_x, end_y - start_y
        count_x = max(1, int(np.ceil(box_width / size)))
        count_y = max(1, int(np.ceil(box_height / size)))
        x = start_x + (np.arange(size * count_x) + 0.5) * box_width / (size * count_x)
        y = start_y + (np.arange(size * count_y) + 0.5) * box_height / (size * count_y)
        grid_x, grid_y = np.meshgrid(x, y)
        valid = (grid_x >= -1) & (grid_x <= width) & (grid_y >= -1) & (grid_y <= height)
        grid_x = np.clip(grid_x, 0, width - 1)
        grid_y = np.clip(grid_y, 0, height - 1)
        x0, y0 = grid_x.astype(int), grid_y.astype(int)
        x1, y1 = np.minimum(x0 + 1, width - 1), np.minimum(y0 + 1, height - 1)
        lx, ly = grid_x - x0, grid_y - y0
        mask = masks[match]
        values = ((1 - ly) * ((1 - lx) * mask[y0, x0] + lx * mask[y0, x1]) +
                  ly * ((1 - lx) * mask[y1, x0] + lx * mask[y1, x1])) * valid
        values = values.reshape(size, count_y, size, count_x).mean(axis=(1, 3))
        targets.append(values >= 0.5)
    return np.asarray(targets, np.float32)


def roi_loss(head, features, proposals, sample, image_index, cfg):
    """Compute R-CNN bbox loss and (when ``head.with_mask``) mask loss."""
    boxes = as_numpy(sample.gt_instances.bboxes).astype(np.float32).reshape(-1, 4)
    labels = as_numpy(sample.gt_instances.labels).astype(np.int32).reshape(-1)
    assigned = assign_boxes(proposals, boxes, cfg['assigner'])
    if cfg['sampler'].get('add_gt_as_proposals', True) and len(boxes):
        proposals = np.concatenate((boxes, proposals), axis=0)
        # Each prepended GT proposal must keep its own identity, including
        # duplicate boxes with different labels (SamplingResult.add_gt_).
        assigned = np.concatenate((np.arange(1, len(boxes) + 1, dtype=np.int32), assigned))
    positive, negative = sample_indices(assigned, cfg['sampler'])
    selected = np.concatenate((positive, negative))
    if not len(selected):
        zero = sum(feat.sum() * 0 for feat in features)
        losses = dict(loss_cls=zero, loss_bbox=zero)
        if head.with_mask:
            losses['loss_mask'] = zero + sum(p.sum() * 0 for p in head.mask_head.parameters())
        return losses

    matched = assigned[positive] - 1
    roi_features = head.bbox_roi_extractor(features, jt.array(proposals[selected]).stop_grad(), image_index)
    logits, deltas = head.bbox_head(roi_features)
    classes = np.concatenate((labels[matched], np.full(len(negative), head.bbox_head.num_classes)))
    cls_weight = float(getattr(head.bbox_head, 'loss_cls_cfg', {}).get('loss_weight', 1.0))
    loss_cls = nn.cross_entropy_loss(logits, to_indices(classes)) * cls_weight
    if not len(positive):
        losses = dict(loss_cls=loss_cls, loss_bbox=deltas.sum() * 0)
        if head.with_mask:
            mask_zero = sum(parameter.sum() * 0 for parameter in head.mask_head.parameters())
            losses['loss_mask'] = mask_zero + roi_features.sum() * 0
        return losses

    positive_deltas = deltas[:len(positive)]
    if not head.bbox_head.class_agnostic:
        positive_deltas = positive_deltas.reshape(-1, head.bbox_head.num_classes, 4)[
            jt.arange(len(positive)), to_indices(labels[matched])]
    target = encode_boxes(proposals[positive], boxes[matched], head.bbox_head.means, head.bbox_head.stds)
    loss_bbox = regression_loss(positive_deltas, target, head.bbox_head.loss_bbox_cfg, len(selected))
    losses = dict(loss_cls=loss_cls, loss_bbox=loss_bbox)
    if head.with_mask:
        mask_features = head.mask_roi_extractor(features, jt.array(proposals[positive]).stop_grad(), image_index)
        mask_logits = head.mask_head(mask_features)[jt.arange(len(positive)), to_indices(labels[matched])]
        masks = padded_masks(sample)
        mask_target = crop_mask_targets(masks, proposals[positive], matched, cfg['mask_size'])
        losses['loss_mask'] = _binary_cross_entropy_with_logits(
            mask_logits, jt.array(mask_target).stop_grad()).mean()
    return losses


def semantic_loss(head, features, samples):
    logits = head(features)
    height, width = logits.shape[-2:]
    targets = []
    for sample in samples:
        target = as_numpy(sample.gt_sem_seg.sem_seg)[0].astype(np.int32)
        pad_h, pad_w = sample.batch_input_shape
        target = np.pad(target, ((0, pad_h - target.shape[0]), (0, pad_w - target.shape[1])), constant_values=255)
        target = cv2.resize(target, (width, height), interpolation=cv2.INTER_NEAREST)
        things = target < head.num_things_classes
        stuff = (target >= head.num_things_classes) & (target < 255)
        target[stuff] -= head.num_things_classes
        target[things] = head.num_stuff_classes
        targets.append(target)
    target = np.stack(targets)
    valid = target != head.ignore_index
    safe_target = np.where(valid, target, 0)
    flattened = logits.transpose(0, 2, 3, 1).reshape(-1, logits.shape[1])
    pixel_losses = nn.cross_entropy_loss(flattened, to_indices(safe_target.reshape(-1)), reduction='none')
    # MMDetection's default avg_non_ignore=False includes ignored pixels in the divisor.
    return (pixel_losses * jt.array(valid.reshape(-1).astype(np.float32))).mean() * head.loss_seg_weight
