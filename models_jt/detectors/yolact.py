"""Single-stage instance segmentation with the Jittor YOLACT heads."""

import jittor as jt
import numpy as np
from mmengine.structures import InstanceData

from utils.builder import build_head

from .single_stage import SingleStageDetector
from ..losses.segmentation_training import yolact_loss


class YOLACT(SingleStageDetector):
    """YOLACT prediction and tensor output for the Jittor backend."""

    def __init__(self, backbone, neck, bbox_head, mask_head, test_cfg,
                 data_preprocessor=None, train_cfg=None):
        super().__init__(backbone=backbone, neck=neck, bbox_head=bbox_head,
                         test_cfg=test_cfg, data_preprocessor=data_preprocessor)
        self.mask_head = build_head(mask_head)
        self.train_cfg = train_cfg

    def forward(self, inputs, data_samples=None, mode='tensor'):
        if mode not in ('predict', 'tensor', 'loss'):
            raise ValueError(f'Unknown mode {mode}')
        if mode == 'loss' and self.train_cfg is None:
            raise ValueError('YOLACT training requires model.train_cfg')

        features = self.extract_feat(inputs)
        levels = self.bbox_head(features)
        prototypes = self.mask_head(features[0])
        if mode == 'loss':
            return yolact_loss(self, features, levels, prototypes, data_samples)
        if mode == 'tensor':
            return levels, prototypes

        for image_index, sample in enumerate(data_samples):
            boxes, scores, labels, coeffs = self.bbox_head.predict(
                levels, sample, image_index, self.test_cfg)
            masks = self.mask_head.predict(
                prototypes[image_index], boxes, coeffs, sample, self.test_cfg)
            scale = jt.array(np.tile(sample.scale_factor, 2)).float32()
            sample.pred_instances = InstanceData(
                bboxes=(boxes / scale).numpy(),
                scores=scores.numpy(),
                labels=labels.numpy().astype(np.int64),
                masks=masks.numpy())
        return data_samples
