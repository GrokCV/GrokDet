# Copyright (c) OpenMMLab. All rights reserved.
"""Local ConvNeXt backbone without an MMPreTrain dependency."""

from itertools import chain
from typing import Sequence

import torch
import torch.nn as nn
import torch.utils.checkpoint as cp

from mmcv.cnn.bricks import DropPath
from mmengine.model import BaseModule, ModuleList, Sequential


class LayerNorm2d(nn.LayerNorm):
    """LayerNorm supporting channel-last and channel-first tensors."""

    def forward(self, x, data_format='channel_first'):
        if data_format == 'channel_last':
            return super().forward(x)
        if data_format != 'channel_first':
            raise ValueError(f'Unsupported data format: {data_format}')
        return super().forward(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class ConvNeXtBlock(BaseModule):
    """ConvNeXt v1 block with MMPreTrain-compatible parameter names."""

    def __init__(self, in_channels, drop_path_rate=0.,
                 layer_scale_init_value=1e-6, with_cp=False):
        super().__init__()
        self.with_cp = with_cp
        self.depthwise_conv = nn.Conv2d(
            in_channels, in_channels, 7, padding=3, groups=in_channels)
        self.norm = LayerNorm2d(in_channels, eps=1e-6)
        self.pointwise_conv1 = nn.Linear(in_channels, 4 * in_channels)
        self.act = nn.GELU()
        self.pointwise_conv2 = nn.Linear(4 * in_channels, in_channels)
        self.gamma = nn.Parameter(
            layer_scale_init_value * torch.ones(in_channels)
        ) if layer_scale_init_value > 0 else None
        self.drop_path = (DropPath(drop_path_rate)
                          if drop_path_rate > 0 else nn.Identity())

    def forward(self, x):
        def _inner_forward(value):
            shortcut = value
            value = self.depthwise_conv(value).permute(0, 2, 3, 1)
            value = self.norm(value, data_format='channel_last')
            value = self.pointwise_conv2(
                self.act(self.pointwise_conv1(value)))
            value = value.permute(0, 3, 1, 2)
            if self.gamma is not None:
                value = value * self.gamma.view(1, -1, 1, 1)
            return shortcut + self.drop_path(value)

        if self.with_cp and x.requires_grad:
            return cp.checkpoint(_inner_forward, x, use_reentrant=False)
        return _inner_forward(x)


class ConvNeXt(BaseModule):
    """ConvNeXt v1 feature backbone used by GrokDet detection configs."""

    arch_settings = {
        'tiny': dict(depths=[3, 3, 9, 3], channels=[96, 192, 384, 768]),
        'small': dict(depths=[3, 3, 27, 3], channels=[96, 192, 384, 768]),
        'base': dict(depths=[3, 3, 27, 3],
                     channels=[128, 256, 512, 1024]),
        'large': dict(depths=[3, 3, 27, 3],
                      channels=[192, 384, 768, 1536]),
        'xlarge': dict(depths=[3, 3, 27, 3],
                       channels=[256, 512, 1024, 2048]),
    }

    def __init__(self, arch='tiny', in_channels=3, stem_patch_size=4,
                 drop_path_rate=0., layer_scale_init_value=1e-6,
                 out_indices=-1, frozen_stages=0,
                 gap_before_final_norm=True, with_cp=False, init_cfg=None):
        if init_cfg is None:
            init_cfg = [
                dict(type='TruncNormal', layer=['Conv2d', 'Linear'],
                     std=.02, bias=0.),
                dict(type='Constant', layer=['LayerNorm'], val=1., bias=0.),
            ]
        super().__init__(init_cfg=init_cfg)
        if isinstance(arch, str):
            if arch not in self.arch_settings:
                raise ValueError(f'Unsupported ConvNeXt arch: {arch}')
            arch = self.arch_settings[arch]
        if not isinstance(arch, dict) or not {'depths', 'channels'} <= arch.keys():
            raise TypeError('arch must be a known name or depths/channels dict')
        self.depths, self.channels = arch['depths'], arch['channels']
        if not (isinstance(self.depths, Sequence)
                and len(self.depths) == len(self.channels)):
            raise ValueError('depths and channels must have the same length')
        if isinstance(out_indices, int):
            out_indices = [out_indices]
        self.out_indices = tuple(
            len(self.depths) + i if i < 0 else i for i in out_indices)
        if any(i < 0 or i >= len(self.depths) for i in self.out_indices):
            raise ValueError(f'Invalid out_indices: {self.out_indices}')
        self.frozen_stages = frozen_stages
        self.gap_before_final_norm = gap_before_final_norm

        rates = torch.linspace(0, drop_path_rate, sum(self.depths)).tolist()
        self.downsample_layers = ModuleList([nn.Sequential(
            nn.Conv2d(in_channels, self.channels[0], stem_patch_size,
                      stride=stem_patch_size),
            LayerNorm2d(self.channels[0], eps=1e-6))])
        self.stages = ModuleList()
        block_index = 0
        for stage_index, (depth, channels) in enumerate(
                zip(self.depths, self.channels)):
            if stage_index > 0:
                self.downsample_layers.append(nn.Sequential(
                    LayerNorm2d(self.channels[stage_index - 1], eps=1e-6),
                    nn.Conv2d(self.channels[stage_index - 1], channels, 2,
                              stride=2)))
            self.stages.append(Sequential(*[
                ConvNeXtBlock(
                    channels, rates[block_index + offset],
                    layer_scale_init_value, with_cp)
                for offset in range(depth)
            ]))
            block_index += depth
            if stage_index in self.out_indices:
                self.add_module(
                    f'norm{stage_index}', LayerNorm2d(channels, eps=1e-6))
        self._freeze_stages()

    def forward(self, x):
        outputs = []
        for index, stage in enumerate(self.stages):
            x = stage(self.downsample_layers[index](x))
            if index in self.out_indices:
                norm = getattr(self, f'norm{index}')
                if self.gap_before_final_norm:
                    outputs.append(
                        norm(x.mean((-2, -1), keepdim=True)).flatten(1))
                else:
                    outputs.append(norm(x))
        return tuple(outputs)

    def _freeze_stages(self):
        for index in range(self.frozen_stages):
            modules = self.downsample_layers[index], self.stages[index]
            for module in modules:
                module.eval()
            for parameter in chain.from_iterable(
                    module.parameters() for module in modules):
                parameter.requires_grad = False

    def train(self, mode=True):
        super().train(mode)
        self._freeze_stages()
        return self
