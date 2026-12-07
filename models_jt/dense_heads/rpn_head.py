"""Region proposal head shared by Faster R-CNN, Mask R-CNN, and Panoptic FPN."""

import jittor as jt
import numpy as np
from jittor import nn

from utils.builder import build_loss, build_taskutils
from ..ops import batched_nms
from ..ops.boxes import anchor_targets, cfg_get, flatten_levels, to_indices


class RPNHead(nn.Module):
    """Region Proposal Network head owning both ``loss`` and ``predict``."""

    def __init__(self,
                 in_channels: int,
                 feat_channels: int,
                 anchor_generator: dict,
                 bbox_coder: dict,
                 loss_bbox=None,
                 loss_cls=None,
                 **kwargs) -> None:
        super().__init__()
        self.prior_generator = build_taskutils(anchor_generator)
        self.bbox_coder = build_taskutils(bbox_coder)
        self.ratios = self.prior_generator.ratios
        self.scales = self.prior_generator.scales
        self.strides = self.prior_generator.strides
        self.means = self.bbox_coder.means
        self.stds = self.bbox_coder.stds

        self.loss_cls = build_loss(
            loss_cls or dict(type='CrossEntropyLoss', use_sigmoid=True, loss_weight=1.0))
        self.loss_bbox = build_loss(
            loss_bbox or dict(type='L1Loss', loss_weight=1.0))

        num_anchors = len(self.ratios) * len(self.scales)
        self.rpn_conv = nn.Conv2d(in_channels, feat_channels, 3, padding=1)
        self.rpn_cls = nn.Conv2d(feat_channels, num_anchors, 1)
        self.rpn_reg = nn.Conv2d(feat_channels, num_anchors * 4, 1)

    def init_weights(self) -> None:
        for layer in (self.rpn_conv, self.rpn_cls, self.rpn_reg):
            jt.init.gauss_(layer.weight, std=0.01)
            if layer.bias is not None:
                jt.init.constant_(layer.bias, 0.0)

    def execute(self, features):
        outputs = []
        for feature in features:
            shared = nn.relu(self.rpn_conv(feature))
            outputs.append((self.rpn_cls(shared), self.rpn_reg(shared)))
        return outputs

    def loss(self, outputs, samples, rpn_cfg) -> dict:
        targets = [anchor_targets(self, outputs, sample, rpn_cfg) for sample in samples]
        normalizer = sum(max(1, len(item[0])) + max(1, len(item[1])) for item in targets)
        losses = dict(loss_rpn_cls=0, loss_rpn_bbox=0)
        for image_index, (_, target) in enumerate(zip(samples, targets)):
            positive, negative, _, box_targets = target
            selected = np.concatenate((positive, negative))
            logits = flatten_levels(outputs, image_index, 0, 1).reshape(-1)
            deltas = flatten_levels(outputs, image_index, 1, 4)
            if len(selected):
                binary_target = jt.array(
                    np.concatenate(
                        (np.ones(len(positive)), np.zeros(len(negative)))
                    ).astype(np.float32)
                ).stop_grad()
                losses['loss_rpn_cls'] = losses['loss_rpn_cls'] + self.loss_cls(
                    logits[to_indices(selected)], binary_target, avg_factor=normalizer)
            else:
                losses['loss_rpn_cls'] = losses['loss_rpn_cls'] + logits.sum() * 0
            if len(positive):
                losses['loss_rpn_bbox'] = losses['loss_rpn_bbox'] + self.loss_bbox(
                    deltas[to_indices(positive)],
                    jt.array(box_targets).stop_grad(),
                    avg_factor=normalizer)
            else:
                losses['loss_rpn_bbox'] = losses['loss_rpn_bbox'] + deltas.sum() * 0
        return losses

    def loss_and_predict(self, features, samples, train_cfg):
        outputs = self(features)
        losses = self.loss(outputs, samples, train_cfg['rpn'])
        proposals_list = []
        with jt.no_grad():
            for image_index, sample in enumerate(samples):
                proposals = self.predict(
                    outputs, image_index, sample.img_shape, train_cfg['rpn_proposal']
                ).numpy()
                proposals_list.append(proposals)
        return losses, proposals_list

    def predict(self, outputs, image_index, image_shape, cfg):
        nms_pre = int(cfg_get(cfg, 'nms_pre', 1000))
        min_bbox_size = float(cfg_get(cfg, 'min_bbox_size', 0))
        max_per_img = int(cfg_get(cfg, 'max_per_img', 1000))
        nms_cfg = cfg_get(cfg, 'nms', {})
        iou_threshold = float(cfg_get(nms_cfg, 'iou_threshold', 0.7))

        box_parts, score_parts, level_parts = [], [], []
        for level, (logits, deltas) in enumerate(outputs):
            h, w = logits.shape[-2:]
            priors = self.prior_generator.single_level_grid_priors((h, w), level)
            scores = logits[image_index].transpose(1, 2, 0).reshape(-1).sigmoid()
            deltas = deltas[image_index].transpose(1, 2, 0).reshape(-1, 4)
            if 0 < nms_pre < scores.shape[0]:
                scores, order = jt.topk(scores, nms_pre)
                priors, deltas = priors[order], deltas[order]
            boxes = self.bbox_coder.decode(priors, deltas, max_shape=image_shape)
            widths = boxes[:, 2] - boxes[:, 0]
            heights = boxes[:, 3] - boxes[:, 1]
            valid = jt.where((widths > min_bbox_size) & (heights > min_bbox_size))[0]
            if not valid.numel():
                continue
            box_parts.append(boxes[valid])
            score_parts.append(scores[valid])
            level_parts.append(jt.full((valid.numel(),), level, dtype='int32'))
        if not box_parts:
            return jt.zeros((0, 4), dtype='float32')
        boxes = jt.concat(box_parts, dim=0)
        scores = jt.concat(score_parts, dim=0)
        keep = batched_nms(
            boxes, scores, jt.concat(level_parts, dim=0), iou_threshold, max_per_img)
        return boxes[keep]
