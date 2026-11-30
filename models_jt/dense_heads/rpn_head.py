"""Region proposal inference shared by Mask R-CNN and Panoptic FPN."""

import jittor as jt
from jittor import nn

from ..ops import batched_nms
from ..ops.boxes import decode_boxes, grid_priors


class RPNHead(nn.Module):
    def __init__(self, in_channels, feat_channels, anchor_generator, bbox_coder,
                 loss_bbox=None, loss_cls=None):
        super().__init__()
        self.loss_bbox_cfg = loss_bbox or dict(type='L1Loss', loss_weight=1.0)
        self.ratios = anchor_generator['ratios']
        self.scales = anchor_generator['scales']
        self.strides = anchor_generator['strides']
        self.means = bbox_coder['target_means']
        self.stds = bbox_coder['target_stds']
        num_anchors = len(self.ratios) * len(self.scales)
        self.rpn_conv = nn.Conv(in_channels, feat_channels, 3, padding=1)
        self.rpn_cls = nn.Conv(feat_channels, num_anchors, 1)
        self.rpn_reg = nn.Conv(feat_channels, num_anchors * 4, 1)

    def execute(self, features):
        outputs = []
        for feature in features:
            shared = nn.relu(self.rpn_conv(feature))
            outputs.append((self.rpn_cls(shared), self.rpn_reg(shared)))
        return outputs

    def predict(self, outputs, image_index, image_shape, cfg):
        box_parts, score_parts, level_parts = [], [], []
        for level, ((logits, deltas), stride) in enumerate(zip(outputs, self.strides)):
            h, w = logits.shape[-2:]
            priors = grid_priors(h, w, stride, stride, (0, 0), self.ratios, self.scales)
            scores = logits[image_index].transpose(1, 2, 0).reshape(-1).sigmoid()
            deltas = deltas[image_index].transpose(1, 2, 0).reshape(-1, 4)
            if 0 < cfg.nms_pre < scores.shape[0]:
                scores, order = jt.topk(scores, cfg.nms_pre)
                priors, deltas = priors[order], deltas[order]
            boxes = decode_boxes(priors, deltas, self.means, self.stds, image_shape)
            widths, heights = (boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1])
            valid = jt.where((widths > cfg.min_bbox_size) &
                             (heights > cfg.min_bbox_size))[0]
            box_parts.append(boxes[valid])
            score_parts.append(scores[valid])
            level_parts.append(jt.full((valid.numel(),), level, dtype='int32'))
        boxes, scores = jt.concat(box_parts), jt.concat(score_parts)
        keep = batched_nms(boxes, scores, jt.concat(level_parts),
                           cfg.nms.iou_threshold, cfg.max_per_img)
        return boxes[keep]
