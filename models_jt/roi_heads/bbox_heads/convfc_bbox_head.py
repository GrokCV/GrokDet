"""Shared 2FC bounding box head matching ``models/roi_heads/bbox_heads/convfc_bbox_head.py``."""

import jittor as jt
import numpy as np
from jittor import nn

from utils.builder import build_loss, build_taskutils
from ...ops import batched_nms
from ...ops.boxes import cfg_get, to_indices


class Shared2FCBBoxHead(nn.Module):
    """Two shared FC layers followed by classification and box regression heads."""

    def __init__(self,
                 in_channels: int,
                 fc_out_channels: int,
                 roi_feat_size: int,
                 num_classes: int,
                 bbox_coder: dict,
                 reg_class_agnostic: bool = False,
                 loss_bbox=None,
                 loss_cls=None,
                 **kwargs) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.class_agnostic = bool(reg_class_agnostic)
        self.bbox_coder = build_taskutils(bbox_coder)
        self.means = self.bbox_coder.means
        self.stds = self.bbox_coder.stds
        self.loss_cls = build_loss(
            loss_cls or dict(type='CrossEntropyLoss', use_sigmoid=False, loss_weight=1.0))
        self.loss_bbox = build_loss(
            loss_bbox or dict(type='L1Loss', loss_weight=1.0))

        self.shared_fcs = nn.ModuleList([
            nn.Linear(in_channels * roi_feat_size ** 2, fc_out_channels),
            nn.Linear(fc_out_channels, fc_out_channels)])
        self.fc_cls = nn.Linear(fc_out_channels, self.num_classes + 1)
        self.fc_reg = nn.Linear(
            fc_out_channels, 4 if self.class_agnostic else 4 * self.num_classes)

    def init_weights(self) -> None:
        for fc in self.shared_fcs:
            jt.init.xavier_uniform_(fc.weight)
            jt.init.constant_(fc.bias, 0.0)
        for fc, std in ((self.fc_cls, 0.01), (self.fc_reg, 0.001)):
            jt.init.gauss_(fc.weight, std=std)
            jt.init.constant_(fc.bias, 0.0)

    def execute(self, roi_features: jt.Var):
        feature = roi_features.flatten(1)
        for layer in self.shared_fcs:
            feature = nn.relu(layer(feature))
        return self.fc_cls(feature), self.fc_reg(feature)

    def loss(self,
             roi_features: jt.Var,
             proposals_pos: np.ndarray,
             gt_boxes_matched: np.ndarray,
             gt_labels_matched: np.ndarray,
             num_neg: int):
        logits, deltas = self(roi_features)
        num_pos = len(proposals_pos)
        num_total = num_pos + num_neg
        classes = np.concatenate(
            (gt_labels_matched, np.full(num_neg, self.num_classes, dtype=np.int32)))
        loss_cls = self.loss_cls(logits, to_indices(classes))
        if not num_pos:
            return dict(loss_cls=loss_cls, loss_bbox=deltas.sum() * 0)

        positive_deltas = deltas[:num_pos]
        if not self.class_agnostic:
            positive_deltas = positive_deltas.reshape(-1, self.num_classes, 4)[
                jt.arange(num_pos), to_indices(gt_labels_matched)]
        target = self.bbox_coder.encode(proposals_pos, gt_boxes_matched)
        loss_bbox = self.loss_bbox(
            positive_deltas, jt.array(target).stop_grad(), avg_factor=num_total)
        return dict(loss_cls=loss_cls, loss_bbox=loss_bbox)

    def predict(self, roi_features, proposals, image_shape, cfg):
        score_thr = float(cfg_get(cfg, 'score_thr', 0.05))
        max_per_img = int(cfg_get(cfg, 'max_per_img', 100))
        nms_cfg = cfg_get(cfg, 'nms', {})
        iou_threshold = float(cfg_get(nms_cfg, 'iou_threshold', 0.5))
        class_agnostic_nms = bool(cfg_get(nms_cfg, 'class_agnostic', False))

        logits, deltas = self(roi_features)
        scores = nn.softmax(logits, dim=1)[:, :-1]
        candidates = jt.where((scores > score_thr).reshape(-1))[0]
        proposal_index = candidates // self.num_classes
        labels = candidates % self.num_classes
        if not candidates.numel():
            return proposals[:0], scores[:0, 0], labels

        if self.class_agnostic:
            matched_deltas = deltas[proposal_index]
        else:
            matched_deltas = deltas.reshape(-1, 4)[candidates]
        boxes = self.bbox_coder.decode(
            proposals[proposal_index], matched_deltas, max_shape=image_shape)
        confidences = scores.reshape(-1)[candidates]
        groups = jt.zeros_like(labels) if class_agnostic_nms else labels
        keep = batched_nms(boxes, confidences, groups, iou_threshold, max_per_img)
        return boxes[keep], confidences[keep], labels[keep]
