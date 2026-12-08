# Copyright (c) OpenMMLab. All rights reserved.
"""Linear ReID head on the Jittor backend matching ``models/reid/linear_reid_head.py``."""

from typing import Optional

import jittor as jt
from jittor import nn

from structures import ReIDDataSample
from utils.builder import build_loss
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
        self.loss_cls = build_loss(loss_cls) if loss_cls else None
        self.loss_triplet = build_loss(loss_triplet) if loss_triplet else None
        if self.loss_cls is not None and (not isinstance(num_classes, int) or num_classes < 1):
            raise ValueError('num_classes must be positive when loss_cls is configured')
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
        if self.loss_cls is not None:
            self.bn = nn.BatchNorm1d(self.out_channels)
            self.classifier = nn.Linear(self.out_channels, self.num_classes)

    def init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                jt.init.gauss_(module.weight, std=0.01)
                if module.bias is not None:
                    jt.init.constant_(module.bias, 0.)

    def loss(self, feats, data_samples):
        return self.loss_by_feat(self(feats), data_samples)

    def loss_by_feat(self, feats, data_samples):
        labels = jt.concat([jt.array(sample.gt_label.label).reshape(-1)
                            for sample in data_samples]).int32()
        if labels.numel() != feats.shape[0]:
            raise ValueError('ReID labels and flattened image batch must have equal lengths')
        losses = {}
        if self.loss_triplet is not None:
            losses['triplet_loss'] = self.loss_triplet(feats, labels)
        if self.loss_cls is not None:
            logits = self.classifier(self.bn(feats))
            losses['ce_loss'] = self.loss_cls(logits, labels)
            ranking, _ = jt.argsort(logits, dim=1, descending=True)
            for k in self.topk:
                losses[f'accuracy_top-{k}'] = (
                    ranking[:, :k] == labels[:, None]).any(1).float32().mean() * 100
        if not losses:
            raise ValueError('ReID training requires loss_cls or loss_triplet')
        return losses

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
