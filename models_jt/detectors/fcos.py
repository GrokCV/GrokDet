from backends.jittor_backend import JtBaseModel
from utils.builder import build_backbone, build_neck, build_head
from ..dense_heads.fcos_postprocess import predict


class FCOS(JtBaseModel):

    def __init__(self, backbone, neck, bbox_head, data_preprocessor, test_cfg):
        super().__init__(data_preprocessor)
        self.backbone = build_backbone(backbone)
        self.neck = build_neck(neck)
        self.head = build_head(bbox_head)
        self.test_cfg = test_cfg

    def train(self):
        super().train()
        self.backbone.freeze()
        return self

    def forward(self, inputs, data_samples=None, mode='tensor'):
        levels = self.head(self.neck(self.backbone(inputs)))
        if mode == 'loss':
            return self.head.loss(levels, data_samples)
        if mode == 'predict':
            return predict(levels, data_samples, self.head.strides,
                           self.test_cfg)
        if mode == 'tensor':
            return levels
        raise ValueError(f'Unknown forward mode {mode!r}')
