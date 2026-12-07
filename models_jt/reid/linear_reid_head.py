# Copyright (c) OpenMMLab. All rights reserved.
"""Linear ReID head on the Jittor backend matching ``models/reid/linear_reid_head.py``."""

from typing import Optional

from jittor import nn

from structures import ReIDDataSample
from .fc_module import FcModule


class LinearReIDHead(nn.Module):
    """Linear head for re-identification embedding extraction."""

    def __init__(self,
                 num_fcs: int = 1,
                 in_channels: int = 2048,
                 fc_channels: int = 1024,
                 out_channels: int = 128,
                 norm_cfg: Optional[dict] = None,
                 act_cfg: Optional[dict] = None,
                 num_classes: Optional[int] = None,
                 loss_cls: Optional[dict] = None,
                 loss_triplet: Optional[dict] = None,
                 topk=(1, ),
                 init_cfg=None,
                 **kwargs) -> None:
        super().__init__()
        self.num_fcs = int(num_fcs)
        self.in_channels = int(in_channels)
        self.fc_channels = int(fc_channels)
        self.out_channels = int(out_channels)
        self.norm_cfg = norm_cfg
        self.act_cfg = act_cfg
        self.num_classes = num_classes
        self.topk = (topk, ) if isinstance(topk, int) else tuple(topk)
        self._init_layers()

    def _init_layers(self) -> None:
        self.fcs = nn.ModuleList([
            FcModule(
                self.in_channels if i == 0 else self.fc_channels,
                self.fc_channels,
                norm_cfg=self.norm_cfg,
                act_cfg=self.act_cfg)
            for i in range(self.num_fcs)
        ])
        fc_out_in = self.in_channels if self.num_fcs == 0 else self.fc_channels
        self.fc_out = nn.Linear(fc_out_in, self.out_channels)

    def execute(self, feats):
        feats = feats[-1]
        for layer in self.fcs:
            feats = layer(feats)
        return self.fc_out(feats)

    def predict(self, feats, data_samples=None):
        return self.predict_by_feat(self(feats), data_samples)

    def predict_by_feat(self, feats, data_samples=None):
        if data_samples is not None:
            for data_sample, feat in zip(data_samples, feats):
                data_sample.pred_feature = feat
            return data_samples
        outputs = []
        for feat in feats:
            sample = ReIDDataSample()
            sample.pred_feature = feat
            outputs.append(sample)
        return outputs
