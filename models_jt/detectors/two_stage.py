"""Base class for two-stage detectors on the Jittor backend."""

from backends.jittor_backend import JtBaseModel
from utils.builder import build_backbone, build_head, build_neck

from ..ops.boxes import cfg_get


class TwoStageDetector(JtBaseModel):
    """Base class for two-stage detectors matching ``models/detectors/two_stage.py``."""

    def __init__(self,
                 backbone,
                 neck=None,
                 rpn_head=None,
                 roi_head=None,
                 train_cfg=None,
                 test_cfg=None,
                 data_preprocessor=None,
                 init_cfg=None) -> None:
        super().__init__(data_preprocessor=data_preprocessor, init_cfg=init_cfg)
        self.backbone = build_backbone(backbone)
        self.neck = build_neck(neck) if neck is not None else None
        self.rpn_head = build_head(rpn_head) if rpn_head is not None else None
        self.roi_head = build_head(roi_head) if roi_head is not None else None
        self.train_cfg = train_cfg
        self.test_cfg = test_cfg

    @property
    def with_neck(self) -> bool:
        return self.neck is not None

    @property
    def with_rpn(self) -> bool:
        return self.rpn_head is not None

    @property
    def with_roi_head(self) -> bool:
        return self.roi_head is not None

    def extract_feat(self, inputs):
        feats = self.backbone(inputs)
        if self.with_neck:
            feats = self.neck(feats)
        return feats

    def loss(self, inputs, data_samples) -> dict:
        if self.train_cfg is None:
            raise ValueError(f'{type(self).__name__} training requires model.train_cfg')
        features = self.extract_feat(inputs)
        losses, proposals_list = self.rpn_head.loss_and_predict(
            features, data_samples, self.train_cfg)
        roi_losses = self.roi_head.loss(
            features, proposals_list, data_samples, self.train_cfg['rcnn'])
        losses.update(roi_losses)
        return losses

    def predict_instances(self, features, samples):
        rpn_outputs = self.rpn_head(features)
        rpn_test_cfg = cfg_get(self.test_cfg, 'rpn')
        rcnn_test_cfg = cfg_get(self.test_cfg, 'rcnn')
        instances = []
        for image_index, sample in enumerate(samples):
            proposals = self.rpn_head.predict(
                rpn_outputs, image_index, sample.img_shape, rpn_test_cfg)
            instances.append(
                self.roi_head.predict(
                    features, proposals, sample, image_index, rcnn_test_cfg))
        return instances

    def forward(self, inputs, data_samples=None, mode: str = 'tensor'):
        if mode not in ('tensor', 'predict', 'loss'):
            raise ValueError(f'Unknown mode {mode!r}')
        if mode == 'loss':
            return self.loss(inputs, data_samples)
        features = self.extract_feat(inputs)
        if mode == 'tensor':
            return self.rpn_head(features)
        instances = self.predict_instances(features, data_samples)
        for sample, prediction in zip(data_samples, instances):
            sample.pred_instances = prediction
        return data_samples
