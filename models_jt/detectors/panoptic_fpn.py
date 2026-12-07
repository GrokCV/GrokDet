"""Panoptic FPN sharing the Mask R-CNN two-stage instance branch."""

from utils.builder import build_head

from ..ops.boxes import cfg_get
from .mask_rcnn import MaskRCNN


class PanopticFPN(MaskRCNN):
    """Panoptic FPN matching ``models/detectors/panoptic_fpn.py``."""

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

    def loss(self, inputs, data_samples) -> dict:
        if self.train_cfg is None:
            raise ValueError('Panoptic FPN training requires model.train_cfg')
        features = self.extract_feat(inputs)
        losses, proposals_list = self.rpn_head.loss_and_predict(
            features, data_samples, self.train_cfg)
        losses.update(
            self.roi_head.loss(features, proposals_list, data_samples, self.train_cfg['rcnn']))
        losses.update(self.semantic_head.loss(features, data_samples))
        return losses

    def forward(self, inputs, data_samples=None, mode='tensor'):
        if mode not in ('tensor', 'predict', 'loss'):
            raise ValueError(f'Unknown mode {mode!r}')
        if mode == 'loss':
            return self.loss(inputs, data_samples)
        features = self.extract_feat(inputs)
        if mode == 'tensor':
            return self.rpn_head(features), self.semantic_head(features)
        instances = self.predict_instances(features, data_samples)
        semantic_labels = self.semantic_head.predict(features, data_samples)
        panoptic_cfg = cfg_get(self.test_cfg, 'panoptic')
        for sample, prediction, labels in zip(data_samples, instances, semantic_labels):
            sample.pred_panoptic_seg = self.panoptic_fusion_head.predict(
                prediction, labels, panoptic_cfg)
        return data_samples
