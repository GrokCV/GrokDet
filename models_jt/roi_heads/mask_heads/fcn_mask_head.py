"""FCN instance mask head matching ``models/roi_heads/mask_heads/fcn_mask_head.py``."""

import jittor as jt
import numpy as np
from jittor import nn

from utils.builder import build_loss
from ...layers.conv_module import ConvModule
from ...ops.boxes import to_indices
from ...ops.roi_align import roi_align


def crop_mask_targets(masks, boxes, matched, size) -> jt.Var:
    """Aligned adaptive average RoIAlign on ground-truth masks using native ``roi_align``."""
    out_h, out_w = (int(size), int(size)) if isinstance(size, int) else (int(size[0]), int(size[1]))
    if not len(boxes):
        return jt.zeros((0, out_h, out_w), dtype='float32').stop_grad()
    boxes_np = np.asarray(boxes, dtype=np.float32)
    matched_np = np.asarray(matched, dtype=np.int32)
    masks_np = np.asarray(masks, dtype=np.float32)
    chunks, order_parts = [], []
    for gt_idx in np.unique(matched_np):
        sel = np.flatnonzero(matched_np == gt_idx)
        feat = jt.array(masks_np[gt_idx:gt_idx + 1][None]).stop_grad()
        roi_boxes = jt.array(boxes_np[sel]).stop_grad()
        pooled = roi_align(
            feat, roi_boxes, output_size=(out_h, out_w),
            spatial_scale=1.0, sampling_ratio=0, aligned=True)
        chunks.append((pooled[:, 0] >= 0.5).float32())
        order_parts.append(to_indices(sel))
    inv_order, _ = jt.argsort(jt.concat(order_parts))
    return jt.concat(chunks, dim=0)[inv_order.stop_grad()].stop_grad()


def padded_gt_masks(sample) -> np.ndarray:
    masks = sample.gt_instances.masks.to_ndarray().astype(np.float32)
    height, width = sample.batch_input_shape
    return np.pad(masks, ((0, 0), (0, height - masks.shape[1]), (0, width - masks.shape[2])))


class FCNMaskHead(nn.Module):
    """Fully-convolutional mask prediction branch for Mask R-CNN / Panoptic FPN."""

    def __init__(self,
                 in_channels: int = 256,
                 conv_out_channels: int = 256,
                 num_classes: int = 80,
                 num_convs: int = 4,
                 conv_cfg=None,
                 norm_cfg=None,
                 loss_mask=None,
                 **kwargs) -> None:
        super().__init__()
        self.convs = nn.ModuleList([
            ConvModule(
                in_channels if i == 0 else conv_out_channels,
                conv_out_channels,
                3,
                padding=1,
                conv_cfg=conv_cfg,
                norm_cfg=norm_cfg)
            for i in range(num_convs)
        ])
        self.upsample = nn.ConvTranspose(conv_out_channels, conv_out_channels, 2, stride=2)
        self.conv_logits = nn.Conv2d(conv_out_channels, num_classes, 1)
        self.loss_mask = build_loss(
            loss_mask or dict(type='CrossEntropyLoss', use_mask=True, loss_weight=1.0))

    def init_weights(self) -> None:
        for mod in self.modules():
            if isinstance(mod, (nn.Conv2d, nn.ConvTranspose)):
                jt.init.kaiming_normal_(mod.weight, mode='fan_out', nonlinearity='relu')
                if mod.bias is not None:
                    jt.init.constant_(mod.bias, 0.0)

    def execute(self, roi_features: jt.Var) -> jt.Var:
        for layer in self.convs:
            roi_features = layer(roi_features)
        return self.conv_logits(nn.relu(self.upsample(roi_features)))

    def loss(self,
             mask_features: jt.Var,
             proposals_pos: np.ndarray,
             matched: np.ndarray,
             gt_labels_matched: np.ndarray,
             sample,
             mask_size) -> jt.Var:
        mask_logits = self(mask_features)[
            jt.arange(len(proposals_pos)), to_indices(gt_labels_matched)]
        masks = padded_gt_masks(sample)
        mask_target = crop_mask_targets(masks, proposals_pos, matched, mask_size)
        return self.loss_mask(mask_logits, mask_target)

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
            values = nn.grid_sample(
                masks[start:start + count], grid, mode='bilinear',
                padding_mode='zeros', align_corners=False)[:, 0]
            outputs.append((values >= threshold) if threshold >= 0 else (values * 255).uint8())
        return jt.concat(outputs)
