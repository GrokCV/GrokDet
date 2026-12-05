"""Region proposal head shared by Faster R-CNN, Mask R-CNN, and Panoptic FPN."""

import jittor as jt
from jittor import nn

from ..ops import batched_nms
from ..ops.boxes import cfg_get, decode_boxes, grid_priors, resolve_anchor_scales


class RPNHead(nn.Module):
    def __init__(self, in_channels, feat_channels, anchor_generator, bbox_coder,
                 loss_bbox=None, loss_cls=None, **kwargs):
        super().__init__()
        self.loss_cls_cfg = loss_cls or dict(type='CrossEntropyLoss', use_sigmoid=True, loss_weight=1.0)
        self.loss_bbox_cfg = loss_bbox or dict(type='L1Loss', loss_weight=1.0)
        self.ratios = list(anchor_generator['ratios'])
        self.scales = resolve_anchor_scales(anchor_generator)
        self.strides = list(anchor_generator['strides'])
        self.means = list(bbox_coder['target_means'])
        self.stds = list(bbox_coder['target_stds'])
        num_anchors = len(self.ratios) * len(self.scales)
        self.rpn_conv = nn.Conv(in_channels, feat_channels, 3, padding=1)
        self.rpn_cls = nn.Conv(feat_channels, num_anchors, 1)
        self.rpn_reg = nn.Conv(feat_channels, num_anchors * 4, 1)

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

    def predict(self, outputs, image_index, image_shape, cfg):
        nms_pre = int(cfg_get(cfg, 'nms_pre', 1000))
        min_bbox_size = float(cfg_get(cfg, 'min_bbox_size', 0))
        max_per_img = int(cfg_get(cfg, 'max_per_img', 1000))
        nms_cfg = cfg_get(cfg, 'nms', {})
        iou_threshold = float(cfg_get(nms_cfg, 'iou_threshold', 0.7))

        box_parts, score_parts, level_parts = [], [], []
        for level, ((logits, deltas), stride) in enumerate(zip(outputs, self.strides)):
            h, w = logits.shape[-2:]
            priors = grid_priors(h, w, stride, stride, (0, 0), self.ratios, self.scales)
            scores = logits[image_index].transpose(1, 2, 0).reshape(-1).sigmoid()
            deltas = deltas[image_index].transpose(1, 2, 0).reshape(-1, 4)
            if 0 < nms_pre < scores.shape[0]:
                scores, order = jt.topk(scores, nms_pre)
                priors, deltas = priors[order], deltas[order]
            boxes = decode_boxes(priors, deltas, self.means, self.stds, image_shape)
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
        keep = batched_nms(boxes, scores, jt.concat(level_parts, dim=0),
                           iou_threshold, max_per_img)
        return boxes[keep]
