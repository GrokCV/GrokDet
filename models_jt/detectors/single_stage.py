from backends.jittor_backend import JtBaseModel
from utils.builder import build_backbone, build_head, build_neck


class SingleStageDetector(JtBaseModel):
    """Base class for single-stage detectors on the Jittor backend."""

    def __init__(self,
                 backbone,
                 neck=None,
                 bbox_head=None,
                 train_cfg=None,
                 test_cfg=None,
                 data_preprocessor=None,
                 init_cfg=None) -> None:
        super().__init__(data_preprocessor=data_preprocessor, init_cfg=init_cfg)
        self.backbone = build_backbone(backbone)
        self.neck = build_neck(neck) if neck is not None else None
        self.bbox_head = build_head(bbox_head)
        self.train_cfg = train_cfg
        self.test_cfg = test_cfg

    def extract_feat(self, inputs):
        feats = self.backbone(inputs)
        if self.neck is not None:
            feats = self.neck(feats)
        return feats

    def train(self):
        super().train()
        if hasattr(self.backbone, 'freeze'):
            self.backbone.freeze()
        return self

    def forward(self, inputs, data_samples=None, mode: str = 'tensor'):
        feats = self.extract_feat(inputs)
        levels = self.bbox_head(feats)
        if mode == 'loss':
            return self.bbox_head.loss(levels, data_samples)
        if mode == 'predict':
            return self.bbox_head.predict(levels, data_samples, self.test_cfg)
        if mode == 'tensor':
            return levels
        raise ValueError(f'Unknown forward mode {mode!r}')
