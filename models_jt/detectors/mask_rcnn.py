from .two_stage import TwoStageDetector


class MaskRCNN(TwoStageDetector):
    """Mask R-CNN two-stage instance segmentor on the Jittor backend."""

    def __init__(self,
                 backbone,
                 rpn_head,
                 roi_head,
                 train_cfg=None,
                 test_cfg=None,
                 neck=None,
                 data_preprocessor=None,
                 init_cfg=None) -> None:
        super().__init__(
            backbone=backbone,
            neck=neck,
            rpn_head=rpn_head,
            roi_head=roi_head,
            train_cfg=train_cfg,
            test_cfg=test_cfg,
            data_preprocessor=data_preprocessor,
            init_cfg=init_cfg)
