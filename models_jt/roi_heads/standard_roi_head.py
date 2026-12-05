"""The two-stage box and instance mask inference path."""

import jittor as jt
import numpy as np
from jittor import nn
from mmengine.structures import InstanceData

from ..ops import batched_nms
from ..ops.boxes import decode_boxes
from .roi_align import SingleRoIExtractor


class ConvRelu(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv(in_channels, out_channels, 3, padding=1)

    def execute(self, feature):
        return nn.relu(self.conv(feature))


class Shared2FCBBoxHead(nn.Module):
    def __init__(self, in_channels, fc_out_channels, roi_feat_size, num_classes,
                 bbox_coder, reg_class_agnostic, loss_bbox=None, loss_cls=None):
        super().__init__()
        self.loss_bbox_cfg = loss_bbox or dict(type='L1Loss', loss_weight=1.0)
        self.num_classes = num_classes
        self.class_agnostic = reg_class_agnostic
        self.means = bbox_coder['target_means']
        self.stds = bbox_coder['target_stds']
        self.shared_fcs = nn.ModuleList([
            nn.Linear(in_channels * roi_feat_size ** 2, fc_out_channels),
            nn.Linear(fc_out_channels, fc_out_channels)])
        self.fc_cls = nn.Linear(fc_out_channels, num_classes + 1)
        self.fc_reg = nn.Linear(fc_out_channels, 4 if reg_class_agnostic else 4 * num_classes)

    def execute(self, roi_features):
        feature = roi_features.flatten(1)
        for layer in self.shared_fcs:
            feature = nn.relu(layer(feature))
        return self.fc_cls(feature), self.fc_reg(feature)

    def predict(self, roi_features, proposals, image_shape, cfg):
        logits, deltas = self(roi_features)
        scores = nn.softmax(logits, dim=1)[:, :-1]
        candidates = jt.where((scores > cfg.score_thr).reshape(-1))[0]
        proposal_index = candidates // self.num_classes
        labels = candidates % self.num_classes
        if not candidates.numel():
            return proposals[:0], scores[:0, 0], labels

        if self.class_agnostic:
            matched_deltas = deltas[proposal_index]
        else:
            matched_deltas = deltas.reshape(-1, 4)[candidates]
        boxes = decode_boxes(proposals[proposal_index], matched_deltas,
                             self.means, self.stds, image_shape)
        confidences = scores.reshape(-1)[candidates]
        groups = jt.zeros_like(labels) if cfg.nms.get('class_agnostic', False) else labels
        keep = batched_nms(boxes, confidences, groups, cfg.nms.iou_threshold,
                           cfg.max_per_img)
        return boxes[keep], confidences[keep], labels[keep]


class FCNMaskHead(nn.Module):
    def __init__(self, in_channels, conv_out_channels, num_classes, num_convs,
                 loss_mask=None):
        super().__init__()
        self.convs = nn.ModuleList([
            ConvRelu(in_channels if i == 0 else conv_out_channels, conv_out_channels)
            for i in range(num_convs)])
        self.upsample = nn.ConvTranspose(conv_out_channels, conv_out_channels, 2, stride=2)
        self.conv_logits = nn.Conv(conv_out_channels, num_classes, 1)

    def execute(self, roi_features):
        for layer in self.convs:
            roi_features = layer(roi_features)
        return self.conv_logits(nn.relu(self.upsample(roi_features)))

    def paste(self, roi_features, labels, boxes, image_shape, threshold):
        height, width = image_shape[:2]
        logits = self(roi_features)
        masks = logits[jt.arange(len(labels)), labels].sigmoid().unsqueeze(1)
        outputs = []
        count = max(1, 4_000_000 // (height * width))
        xs = jt.arange(width).float32()[None, :] + 0.5
        ys = jt.arange(height).float32()[None, :] + 0.5
        for start in range(0, len(labels), count):
            chunk = boxes[start:start + count]
            x0, y0 = chunk[:, 0:1], chunk[:, 1:2]
            x1, y1 = chunk[:, 2:3], chunk[:, 3:4]
            x = jt.where(x1 != x0, (xs - x0) / (x1 - x0) * 2 - 1, 0)
            y = jt.where(y1 != y0, (ys - y0) / (y1 - y0) * 2 - 1, 0)
            shape = (chunk.shape[0], height, width)
            grid = jt.stack((x[:, None, :].broadcast(shape),
                             y[:, :, None].broadcast(shape)), dim=-1)
            values = nn.grid_sample(masks[start:start + count], grid, mode='bilinear',
                                    padding_mode='zeros', align_corners=False)[:, 0]
            outputs.append((values >= threshold) if threshold >= 0 else (values * 255).uint8())
        return jt.concat(outputs)


def _without_type(config):
    return {key: value for key, value in config.items() if key != 'type'}


class StandardRoIHead(nn.Module):
    def __init__(self, bbox_roi_extractor, bbox_head, mask_roi_extractor, mask_head):
        super().__init__()
        self.bbox_roi_extractor = SingleRoIExtractor(**_without_type(bbox_roi_extractor))
        self.bbox_head = Shared2FCBBoxHead(**_without_type(bbox_head))
        self.mask_roi_extractor = SingleRoIExtractor(**_without_type(mask_roi_extractor))
        self.mask_head = FCNMaskHead(**_without_type(mask_head))

    def predict(self, features, proposals, sample, image_index, cfg):
        scale = jt.array(np.tile(sample.scale_factor, 2)).float32()
        if proposals.shape[0]:
            roi_features = self.bbox_roi_extractor(features, proposals, image_index)
            boxes, scores, labels = self.bbox_head.predict(
                roi_features, proposals, sample.img_shape, cfg)
        else:
            boxes, scores, labels = proposals, jt.zeros((0,)), jt.zeros((0,), dtype='int32')
        original_boxes = boxes / scale
        if boxes.shape[0]:
            roi_features = self.mask_roi_extractor(features, boxes, image_index)
            masks = self.mask_head.paste(roi_features, labels, original_boxes,
                                         sample.ori_shape, cfg.mask_thr_binary).numpy()
        else:
            dtype = bool if cfg.mask_thr_binary >= 0 else np.uint8
            masks = np.empty((0, *sample.ori_shape[:2]), dtype=dtype)
        return InstanceData(bboxes=original_boxes.numpy(), scores=scores.numpy(),
                            labels=labels.numpy().astype(np.int64), masks=masks)
