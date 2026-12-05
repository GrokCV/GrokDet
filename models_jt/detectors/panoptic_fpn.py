"""Panoptic FPN sharing the Mask R-CNN two-stage instance branch."""

from utils.builder import build_head

from ..losses.segmentation_training import semantic_loss, two_stage_loss
from ..ops.boxes import cfg_get
from .mask_rcnn import MaskRCNN


class PanopticFPN(MaskRCNN):
    def __init__(self, backbone, neck, rpn_head, roi_head, test_cfg,
                 data_preprocessor, semantic_head, panoptic_fusion_head,
                 train_cfg=None, init_cfg=None):
        super().__init__(
            backbone=backbone,
            neck=neck,
            rpn_head=rpn_head,
            roi_head=roi_head,
            test_cfg=test_cfg,
            data_preprocessor=data_preprocessor,
            train_cfg=train_cfg,
            init_cfg=init_cfg)
        self.semantic_head = build_head(semantic_head)
        self.panoptic_fusion_head = build_head(panoptic_fusion_head)

    def forward(self, inputs, data_samples=None, mode='tensor'):
        if mode not in ('tensor', 'predict', 'loss'):
            raise ValueError(f'Unknown mode {mode!r}')
        features = self.extract_feat(inputs)
        if mode == 'loss':
            if self.train_cfg is None:
                raise ValueError('Panoptic FPN training requires model.train_cfg')
            losses = two_stage_loss(self, features, data_samples)
            losses['loss_seg'] = semantic_loss(self.semantic_head, features, data_samples)
            return losses
        if mode == 'tensor':
            return self.rpn_head(features), self.semantic_head(features)
        instances = self.predict_instances(features, data_samples)
        semantic_labels = self.semantic_head.predict(features, data_samples)
        panoptic_cfg = cfg_get(self.test_cfg, 'panoptic')
        for sample, prediction, labels in zip(data_samples, instances, semantic_labels):
            sample.pred_panoptic_seg = self.panoptic_fusion_head.predict(
                prediction, labels, panoptic_cfg)
        return data_samples
