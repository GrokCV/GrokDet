# Copyright (c) OpenMMLab. All rights reserved.
"""SimOTA assignment on detached NumPy predictions; no PyTorch dependency."""
from types import SimpleNamespace
import numpy as np
from ...ops.boxes import as_numpy, box_overlaps


class SimOTAAssigner:

    def __init__(self,
                 center_radius=2.5,
                 candidate_topk=10,
                 iou_weight=3.,
                 cls_weight=1.,
                 iou_calculator=None):
        if iou_calculator and iou_calculator.get('type') != 'BboxOverlaps2D':
            raise ValueError('SimOTA requires BboxOverlaps2D')
        self.center_radius = float(center_radius)
        self.candidate_topk = int(candidate_topk)
        self.iou_weight, self.cls_weight = float(iou_weight), float(cls_weight)

    def assign(self,
               pred_instances,
               gt_instances,
               gt_instances_ignore=None,
               **kwargs):
        boxes = as_numpy(pred_instances.bboxes).astype(np.float32)
        scores = as_numpy(pred_instances.scores).astype(np.float32)
        priors = as_numpy(pred_instances.priors).astype(np.float32)
        targets = as_numpy(gt_instances.bboxes).astype(np.float32)
        labels = as_numpy(gt_instances.labels).astype(np.int64)
        assigned = np.zeros(len(boxes), np.int32)
        overlaps = np.zeros(len(boxes), np.float32)
        assigned_labels = np.full(len(boxes), -1, np.int64)
        result = SimpleNamespace(num_gts=len(targets),
                                 gt_inds=assigned,
                                 max_overlaps=overlaps,
                                 labels=assigned_labels)
        if not len(targets) or not len(boxes):
            return result
        centers = priors[:, None, :2]
        inside = ((centers > targets[None, :, :2]) &
                  (centers < targets[None, :, 2:])).all(2)
        gt_centers = (targets[:, :2] + targets[:, 2:]) * .5
        in_center = (np.abs(centers - gt_centers[None])
                     < self.center_radius * priors[:, None, 2:]).all(2)
        candidates = np.flatnonzero((inside | in_center).any(1))
        if not len(candidates):
            return result
        ious = box_overlaps(boxes[candidates], targets)
        # BCE over one-hot classes without allocating [priors, GT, classes].
        probabilities = scores[candidates]
        with np.errstate(divide='ignore'):
            positive = np.maximum(np.log(probabilities), -100.)
            negative = np.maximum(np.log1p(-probabilities), -100.)
        cls_cost = -negative.sum(
            1, keepdims=True) - positive[:, labels] + negative[:, labels]
        cost = (self.cls_weight * cls_cost -
                self.iou_weight * np.log(ious + 1e-7) +
                (~(inside & in_center)[candidates]) * 100000.)
        topk = min(self.candidate_topk, len(candidates))
        dynamic = np.maximum(
            np.sort(ious, axis=0)[-topk:].sum(0).astype(np.int32), 1)
        matches = np.zeros_like(cost, dtype=bool)
        for gt, count in enumerate(dynamic):
            matches[np.argsort(cost[:, gt])[:count], gt] = True
        duplicates = np.flatnonzero(matches.sum(1) > 1)
        matches[duplicates] = False
        matches[duplicates, cost[duplicates].argmin(1)] = True
        selected = np.flatnonzero(matches.any(1))
        matched = matches[selected].argmax(1)
        foreground = candidates[selected]
        assigned[foreground] = matched + 1
        assigned_labels[foreground] = labels[matched]
        overlaps[:] = -100000.
        overlaps[foreground] = ious[selected, matched]
        return result
