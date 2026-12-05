"""Panoptic FPN inference with a shared Mask R-CNN instance branch."""

from ..seg_heads import HeuristicFusionHead, PanopticFPNHead
from .mask_rcnn import MaskRCNN
from ..losses.segmentation_training import two_stage_loss, semantic_loss


class PanopticFPN(MaskRCNN):
    def __init__(self, backbone, neck, rpn_head, roi_head, test_cfg,
                 data_preprocessor, semantic_head, panoptic_fusion_head,
                 train_cfg=None):
        super().__init__(backbone=backbone, neck=neck, rpn_head=rpn_head,
                         roi_head=roi_head, test_cfg=test_cfg,
                         data_preprocessor=data_preprocessor, train_cfg=train_cfg)
        self.semantic_head = PanopticFPNHead(**{key: val for key, val in semantic_head.items()
                                                if key != 'type'})
        self.panoptic_fusion_head = HeuristicFusionHead(
            **{key: val for key, val in panoptic_fusion_head.items() if key != 'type'})

    def forward(self, inputs, data_samples=None, mode='tensor'):
        if mode not in ('tensor', 'predict', 'loss'):
            raise ValueError(f'Unknown mode {mode}')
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
        for sample, prediction, labels in zip(data_samples, instances, semantic_labels):
            sample.pred_panoptic_seg = self.panoptic_fusion_head.predict(
                prediction, labels, self.test_cfg.panoptic)
        return data_samples
