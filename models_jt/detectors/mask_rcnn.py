"""Mask R-CNN inference from the same GrokDet configuration and weights."""

from backends.jittor_backend import JtBaseModel
from utils.builder import build_backbone, build_head, build_neck

from ..roi_heads import StandardRoIHead


class MaskRCNN(JtBaseModel):
    def __init__(self, backbone, neck, rpn_head, roi_head, test_cfg,
                 data_preprocessor, train_cfg=None):
        super().__init__(data_preprocessor=data_preprocessor)
        self.backbone = build_backbone(backbone)
        self.neck = build_neck(neck)
        self.rpn_head = build_head(rpn_head)
        self.roi_head = StandardRoIHead(**{key: val for key, val in roi_head.items()
                                           if key != 'type'})
        self.test_cfg = test_cfg

    def extract_feat(self, inputs):
        return self.neck(self.backbone(inputs))

    def predict_instances(self, features, samples):
        rpn_outputs = self.rpn_head(features)
        instances = []
        for image_index, sample in enumerate(samples):
            proposals = self.rpn_head.predict(rpn_outputs, image_index, sample.img_shape,
                                              self.test_cfg.rpn)
            instances.append(self.roi_head.predict(features, proposals, sample, image_index,
                                                   self.test_cfg.rcnn))
        return instances

    def forward(self, inputs, data_samples=None, mode='tensor'):
        if mode not in ('tensor', 'predict'):
            raise NotImplementedError('Jittor Mask R-CNN currently supports inference only')
        features = self.extract_feat(inputs)
        if mode == 'tensor':
            return self.rpn_head(features)
        instances = self.predict_instances(features, data_samples)
        for sample, prediction in zip(data_samples, instances):
            sample.pred_instances = prediction
        return data_samples
