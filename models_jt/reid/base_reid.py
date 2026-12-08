# Copyright (c) OpenMMLab. All rights reserved.
"""Base ReID model on the Jittor backend matching ``models/reid/base_reid.py``."""

import jittor as jt

from backends.jittor_backend import JtBaseModel, read_checkpoint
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
            path = self.init_cfg['checkpoint']
            payload = read_checkpoint(path)
            state = payload.get('state_dict', payload)
            if any(k.startswith('head.fcs.') or k.startswith('head.fc_out.') for k in state):
                if self.with_head:
                    self.head.init_weights()
                self.load_feature_weights(path)
            else:
                # Classification checkpoints initialize the backbone only;
                # the ReID projection and identity classifier start from scratch.
                converted = {}
                for name, param in self.backbone.state_dict().items():
                    source = next((k for k in (name, 'backbone.' + name,
                                               'backbone.net.' + name) if k in state), None)
                    if source is None or tuple(state[source].shape) != tuple(param.shape):
                        raise ValueError(f'Missing or incompatible pretrained ReID backbone: {name}')
                    converted[name] = state[source]
                self.backbone.load_parameters(converted)
                if self.with_head:
                    self.head.init_weights()
                self.load_report = dict(checkpoint=str(path), loaded=len(converted),
                                        scope='backbone')
        else:
            super().init_weights()
        self._is_init = True

    def load_feature_weights(self, path):
        payload = read_checkpoint(str(path))
        state = payload.get('state_dict', payload)
        expected, converted, used, initialized = self.state_dict(), {}, [], []
        for name, parameter in expected.items():
            legacy = name.replace('backbone.', 'backbone.net.', 1)
            source = name if name in state else legacy
            if source not in state or tuple(state[source].shape) != tuple(parameter.shape):
                if name.startswith(('head.bn.', 'head.classifier.')):
                    initialized.append(name)
                    continue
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
        self.load_report = dict(checkpoint=str(path), loaded=len(used), ignored=ignored,
                                initialized_training_parameters=initialized)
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
        return self.head.loss(self.extract_feat(inputs), data_samples)

    def predict(self, inputs, data_samples=None, **kwargs):
        if not self.with_head:
            raise RuntimeError('ReID prediction requires a head.')
        return self.head.predict(self.extract_feat(inputs), data_samples, **kwargs)

    def forward(self, inputs, data_samples=None, mode: str = 'tensor'):
        if inputs.ndim == 5:
            inputs = inputs.reshape(-1, *inputs.shape[-3:])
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
