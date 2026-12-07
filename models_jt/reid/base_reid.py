# Copyright (c) OpenMMLab. All rights reserved.
"""Base ReID model on the Jittor backend matching ``models/reid/base_reid.py``."""

import jittor as jt

from backends.jittor_backend import JtBaseModel
from utils.builder import build_backbone, build_reid_head, build_reid_neck


class BaseReID(JtBaseModel):
    """Local image-classifier composition used by ReID models."""

    def __init__(self,
                 backbone,
                 neck=None,
                 head=None,
                 data_preprocessor=None,
                 init_cfg=None) -> None:
        super().__init__(data_preprocessor=data_preprocessor, init_cfg=init_cfg)
        self.backbone = (backbone if isinstance(backbone, jt.Module)
                         else build_backbone(backbone))
        self.neck = (
            neck if isinstance(neck, jt.Module) else build_reid_neck(neck)
        ) if neck is not None else None
        self.head = (
            head if isinstance(head, jt.Module) else build_reid_head(head)
        ) if head is not None else None
        self.load_report = None

    @property
    def with_neck(self) -> bool:
        return self.neck is not None

    @property
    def with_head(self) -> bool:
        return self.head is not None

    def init_weights(self) -> None:
        if self._is_init:
            return
        if self.init_cfg and self.init_cfg.get('checkpoint'):
            self.load_feature_weights(self.init_cfg['checkpoint'])
        else:
            super().init_weights()
        self._is_init = True

    def load_feature_weights(self, path):
        payload = jt.load(str(path))
        state = payload.get('state_dict', payload)
        expected, converted, used = self.state_dict(), {}, []
        for name, parameter in expected.items():
            original = name.replace('backbone.net.', 'backbone.')
            source = name if name in state else original
            if source not in state or tuple(state[source].shape) != tuple(parameter.shape):
                raise ValueError(f'Missing or incompatible ReID feature weight: {name}')
            converted[name] = state[source]
            used.append(source)
        self.load_parameters(converted)
        ignored = sorted(set(state) - set(used))
        allowed = lambda k: (
            k.endswith('num_batches_tracked')
            or k.startswith(('head.bn.', 'head.classifier.'))
        )
        if any(not allowed(k) for k in ignored):
            raise ValueError(f'Unexpected unused ReID weights: {ignored}')
        self.load_report = dict(checkpoint=str(path), loaded=len(used), ignored=ignored)
        return self.load_report

    def extract_feat(self, inputs: jt.Var, stage: str = 'neck'):
        if stage not in ('backbone', 'neck'):
            raise ValueError(f'Unsupported ReID feature stage: {stage}')
        feats = self.backbone(inputs)
        if stage == 'backbone':
            return feats
        if self.with_neck:
            feats = self.neck(feats)
        return feats

    def loss(self, inputs, data_samples):
        raise NotImplementedError('The Jittor ReID backend currently supports embedding inference.')

    def predict(self, inputs, data_samples=None, **kwargs):
        if not self.with_head:
            raise RuntimeError('ReID prediction requires a head.')
        return self.head.predict(self.extract_feat(inputs), data_samples, **kwargs)

    def forward(self, inputs, data_samples=None, mode: str = 'tensor'):
        if inputs.ndim == 5:
            assert inputs.shape[0] == 1
            inputs = inputs[0]
        if mode == 'tensor':
            feats = self.extract_feat(inputs)
            return self.head(feats) if self.with_head else feats
        if mode == 'loss':
            if data_samples is None:
                raise ValueError('data_samples are required in loss mode.')
            return self.loss(inputs, data_samples)
        if mode == 'predict':
            return self.predict(inputs, data_samples)
        raise RuntimeError(
            f'Invalid mode "{mode}". Only supports loss, predict and tensor mode')
