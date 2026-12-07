# Copyright (c) OpenMMLab. All rights reserved.
"""Fully-connected module for ReID on the Jittor backend."""

from jittor import nn


class FcModule(nn.Module):
    """Fully-connected layer module matching ``models/reid/fc_module.py``."""

    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 norm_cfg=None,
                 act_cfg=dict(type='ReLU'),
                 inplace: bool = True,
                 init_cfg=None) -> None:
        super().__init__()
        self.norm_cfg = norm_cfg
        self.act_cfg = act_cfg
        self.inplace = inplace
        self.with_norm = norm_cfg is not None
        self.with_activation = act_cfg is not None

        self.fc = nn.Linear(in_channels, out_channels)
        if self.with_norm:
            norm_type = norm_cfg.get('type')
            if norm_type != 'BN1d':
                raise ValueError(f'Unsupported ReID norm_cfg type: {norm_type!r}')
            self.norm_name = 'bn'
            self.bn = nn.BatchNorm1d(out_channels)
        if self.with_activation:
            act_type = act_cfg.get('type')
            if act_type != 'ReLU':
                raise ValueError(f'Unsupported ReID act_cfg type: {act_type!r}')
            self.activate = nn.ReLU()

    @property
    def norm(self):
        return getattr(self, self.norm_name)

    def execute(self, x, activate: bool = True, norm: bool = True):
        x = self.fc(x)
        if norm and self.with_norm:
            x = self.norm(x)
        if activate and self.with_activation:
            x = self.activate(x)
        return x
