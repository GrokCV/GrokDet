"""Standard two-stage RoI head matching ``models/roi_heads/standard_roi_head.py``."""

import jittor as jt
import numpy as np
from jittor import nn
from mmengine.structures import InstanceData

from utils.builder import build_head, build_taskutils
from ..ops.boxes import as_numpy, cfg_get


class StandardRoIHead(nn.Module):
    """Standard RoIHead supporting box-only (Faster R-CNN) and box+mask (Mask R-CNN)."""

    def __init__(self,
                 bbox_roi_extractor,
                 bbox_head,
                 mask_roi_extractor=None,
                 mask_head=None,
                 **kwargs) -> None:
        super().__init__()
        self.bbox_roi_extractor = build_head(bbox_roi_extractor)
        self.bbox_head = build_head(bbox_head)
        self.mask_roi_extractor = (
            build_head(mask_roi_extractor)
            if mask_roi_extractor is not None else None)
        self.mask_head = (
            build_head(mask_head)
            if mask_head is not None else None)

    @property
    def with_mask(self) -> bool:
        return self.mask_head is not None and self.mask_roi_extractor is not None

    def init_weights(self) -> None:
        self.bbox_head.init_weights()
        if self.mask_head is not None:
            self.mask_head.init_weights()

    def loss_single(self, features, proposals, sample, image_index: int, cfg) -> dict:
        boxes = as_numpy(sample.gt_instances.bboxes).astype(np.float32).reshape(-1, 4)
        labels = as_numpy(sample.gt_instances.labels).astype(np.int32).reshape(-1)
        assigner = build_taskutils(cfg['assigner'])
        sampler = build_taskutils(cfg['sampler'])

        assigned = assigner.assign(proposals, boxes).gt_inds
        if cfg['sampler'].get('add_gt_as_proposals', True) and len(boxes):
            proposals = np.concatenate((boxes, proposals), axis=0)
            assigned = np.concatenate(
                (np.arange(1, len(boxes) + 1, dtype=np.int32), assigned))
        sampling = sampler.sample(assigned)
        positive, negative = sampling.pos_inds, sampling.neg_inds
        selected = np.concatenate((positive, negative))

        if not len(selected):
            zero = sum(feat.sum() * 0 for feat in features)
            losses = dict(loss_cls=zero, loss_bbox=zero)
            if self.with_mask:
                losses['loss_mask'] = zero + sum(
                    p.sum() * 0 for p in self.mask_head.parameters())
            return losses

        matched = sampling.pos_assigned_gt_inds
        roi_features = self.bbox_roi_extractor(
            features, jt.array(proposals[selected]).stop_grad(), image_index)
        losses = self.bbox_head.loss(
            roi_features,
            proposals[positive],
            boxes[matched],
            labels[matched],
            num_neg=len(negative))

        if self.with_mask:
            if not len(positive):
                mask_zero = sum(p.sum() * 0 for p in self.mask_head.parameters())
                losses['loss_mask'] = mask_zero + roi_features.sum() * 0
            else:
                mask_features = self.mask_roi_extractor(
                    features, jt.array(proposals[positive]).stop_grad(), image_index)
                losses['loss_mask'] = self.mask_head.loss(
                    mask_features, proposals[positive], matched,
                    labels[matched], sample, cfg['mask_size'])
        return losses

    def loss(self, features, proposals_list, samples, cfg) -> dict:
        per_image = [
            self.loss_single(features, proposals, sample, idx, cfg)
            for idx, (proposals, sample) in enumerate(zip(proposals_list, samples))
        ]
        return {
            name: sum(item[name] for item in per_image) / len(samples)
            for name in per_image[0]
        }

    def predict(self, features, proposals, sample, image_index, cfg):
        scale_np = np.asarray(sample.scale_factor, dtype=np.float32).reshape(-1)
        if scale_np.size == 2:
            scale_np = np.tile(scale_np, 2)
        scale = jt.array(scale_np).float32()
        if proposals.shape[0]:
            roi_features = self.bbox_roi_extractor(features, proposals, image_index)
            boxes, scores, labels = self.bbox_head.predict(
                roi_features, proposals, sample.img_shape, cfg)
        else:
            boxes, scores, labels = proposals, jt.zeros((0,)), jt.zeros((0,), dtype='int32')
        original_boxes = (boxes / scale).float32().stop_grad()
        instance_kwargs = dict(
            bboxes=original_boxes,
            scores=scores.float32().stop_grad(),
            labels=labels.int64().stop_grad())
        if self.with_mask:
            mask_thr = float(cfg_get(cfg, 'mask_thr_binary', 0.5))
            if boxes.shape[0]:
                roi_features = self.mask_roi_extractor(features, boxes, image_index)
                masks = self.mask_head.paste(
                    roi_features, labels, original_boxes,
                    sample.ori_shape, mask_thr).stop_grad()
            else:
                dtype = 'bool' if mask_thr >= 0 else 'uint8'
                masks = jt.zeros((0, *sample.ori_shape[:2]), dtype=dtype).stop_grad()
            instance_kwargs['masks'] = masks
        return InstanceData(**instance_kwargs)
