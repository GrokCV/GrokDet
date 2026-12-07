"""Prototype masks, instance mask assembly, and losses for YOLACT."""

import cv2
import jittor as jt
import numpy as np
from jittor import nn

from ..ops.boxes import as_numpy, flatten_levels, to_indices
from ..roi_heads.mask_heads.fcn_mask_head import padded_gt_masks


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


class SegmentationModule(nn.Module):
    """Auxiliary semantic segmentation convolution carried by YOLACT."""

    def __init__(self, in_channels: int, num_classes: int) -> None:
        super().__init__()
        self.segm_conv = nn.Conv2d(in_channels, num_classes, 1)


class YOLACTProtonet(nn.Module):
    """Generate prototype masks and own both YOLACT mask/segm ``loss`` and ``predict``."""

    def __init__(self,
                 num_classes: int,
                 in_channels: int = 256,
                 proto_channels=(256, 256, 256, None, 256, 32),
                 proto_kernel_sizes=(3, 3, 3, -2, 3, 1),
                 include_last_relu: bool = True,
                 num_protos: int = 32,
                 with_seg_branch: bool = True,
                 loss_mask_weight=None,
                 loss_segm=None,
                 max_masks_to_train=None,
                 **kwargs) -> None:
        super().__init__()
        if len(proto_channels) != len(proto_kernel_sizes) or proto_channels[-1] != num_protos:
            raise ValueError('Prototype layers must end with num_protos channels')
        self.num_protos = int(num_protos)
        self.max_masks_to_train = int(max_masks_to_train or 100)
        self.loss_mask_weight = float(loss_mask_weight or 6.125)
        self.segm_branch = (
            SegmentationModule(in_channels, num_classes) if with_seg_branch else None)
        layers = []
        for channels, kernel in zip(proto_channels, proto_kernel_sizes):
            if kernel > 0:
                layer = nn.Conv2d(in_channels, channels, kernel, padding=kernel // 2)
            elif channels is None:
                layer = nn.Upsample(
                    scale_factor=-kernel, mode='bilinear', align_corners=False)
            else:
                layer = nn.ConvTranspose(in_channels, channels, -kernel, padding=kernel // 2)
            layers.extend((layer, nn.ReLU()))
            if channels is not None:
                in_channels = channels
        self.protonet = nn.Sequential(*(layers if include_last_relu else layers[:-1]))

    def execute(self, feature: jt.Var) -> jt.Var:
        return self.protonet(feature)

    def _loss_single(self, feature, prototypes, coefficients, positive, matched,
                     sample, normalizer: int, batch_size: int) -> dict:
        masks = padded_gt_masks(sample)
        classes = as_numpy(sample.gt_instances.labels).astype(np.int32)
        height, width = prototypes.shape[-2:]
        resized = (
            np.stack([
                cv2.resize(mask, (width, height), interpolation=cv2.INTER_LINEAR)
                for mask in masks
            ]) if len(masks) else np.empty((0, height, width))
        )
        resized = (resized > 0.5).astype(np.float32)

        if self.segm_branch is not None and len(masks):
            semantic_logits = self.segm_branch.segm_conv(feature)[0]
            sem_h, sem_w = semantic_logits.shape[-2:]
            semantic_target = np.zeros(semantic_logits.shape, np.float32)
            for label, mask in zip(classes, masks):
                # Preserve existing PyTorch YOLACT training target convention.
                target_mask = cv2.resize(
                    mask, (sem_w, sem_h), interpolation=cv2.INTER_LINEAR) > 0.5
                semantic_target[label - 1] = np.maximum(
                    semantic_target[label - 1], target_mask)
            loss_semantic = nn.binary_cross_entropy_with_logits(
                semantic_logits,
                jt.array(semantic_target).stop_grad(),
                size_average=False) / (batch_size * sem_h * sem_w)
        else:
            loss_semantic = prototypes.sum() * 0

        if not len(positive):
            return dict(
                loss_mask=prototypes.sum() * 0 + coefficients.sum() * 0,
                loss_segm=loss_semantic)

        selection = (
            np.random.permutation(len(positive))[:self.max_masks_to_train]
            if len(positive) > self.max_masks_to_train else np.arange(len(positive))
        )
        matched = matched[selection]
        coefficients = coefficients[to_indices(positive[selection])]
        predicted = jt.matmul(
            coefficients, prototypes.reshape(prototypes.shape[0], -1)).sigmoid()
        predicted = predicted.reshape(-1, height, width)

        boxes = as_numpy(sample.gt_instances.bboxes)[matched]
        img_h, img_w = sample.img_shape[:2]
        x1, x2 = boxes[:, 0] / img_w * width - 1, boxes[:, 2] / img_w * width + 1
        y1, y2 = boxes[:, 1] / img_h * height - 1, boxes[:, 3] / img_h * height + 1
        x = np.arange(width)[None, None, :]
        y = np.arange(height)[None, :, None]
        inside = (
            (x >= x1[:, None, None]) & (x < x2[:, None, None]) &
            (y >= y1[:, None, None]) & (y < y2[:, None, None]))
        cropped = predicted * jt.array(inside.astype(np.float32)).stop_grad()
        target = jt.array(resized[matched]).stop_grad()
        pixel_loss = _ProbabilityBCE.apply(cropped, target)
        relative_area = np.maximum(
            (boxes[:, 2] - boxes[:, 0]) / img_w *
            (boxes[:, 3] - boxes[:, 1]) / img_h, 1e-6)
        mask_loss = (pixel_loss.mean((1, 2)) / jt.array(relative_area)).sum()
        return dict(
            loss_mask=mask_loss * self.loss_mask_weight / normalizer,
            loss_segm=loss_semantic)

    def loss(self, features, prototypes, levels, targets, samples) -> dict:
        mask_normalizer = max(
            1, sum(min(len(target[0]), self.max_masks_to_train) for target in targets))
        losses = dict(loss_mask=0, loss_segm=0)
        for image_index, (sample, target) in enumerate(zip(samples, targets)):
            positive, _, matched, _ = target
            coefficients = flatten_levels(levels, image_index, 2, self.num_protos)
            mask_losses = self._loss_single(
                features[0][image_index:image_index + 1],
                prototypes[image_index],
                coefficients,
                positive,
                matched,
                sample,
                mask_normalizer,
                len(samples))
            for name, value in mask_losses.items():
                losses[name] = losses[name] + value
        return losses

    def predict(self, prototypes, boxes, coeffs, sample, cfg):
        out_h, out_w = sample.ori_shape[:2]
        if not boxes.shape[0]:
            return jt.zeros((0, out_h, out_w), dtype='bool')

        channels, height, width = prototypes.shape
        masks = jt.matmul(coeffs, prototypes.reshape(channels, -1)).sigmoid()
        masks = masks.reshape(-1, height, width)
        img_h, img_w = sample.img_shape[:2]
        x1 = (boxes[:, 0] / img_w * width - 1).maximum(0)
        x2 = (boxes[:, 2] / img_w * width + 1).minimum(width)
        y1 = (boxes[:, 1] / img_h * height - 1).maximum(0)
        y2 = (boxes[:, 3] / img_h * height + 1).minimum(height)
        x = jt.arange(width).reshape(1, 1, width)
        y = jt.arange(height).reshape(1, height, 1)
        inside = ((x >= x1[:, None, None]) & (x < x2[:, None, None]) &
                  (y >= y1[:, None, None]) & (y < y2[:, None, None]))
        resized = nn.interpolate(
            (masks * inside).unsqueeze(0), size=(out_h, out_w),
            mode='bilinear', align_corners=False)[0]
        masks = resized > cfg['mask_thr']
        return (masks * 255).uint8() if cfg['mask_thr_binary'] < 0 else masks
