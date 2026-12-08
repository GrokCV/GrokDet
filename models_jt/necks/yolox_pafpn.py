# Copyright (c) OpenMMLab. All rights reserved.
"""Native Jittor path aggregation neck for YOLOX."""
import jittor as jt
from jittor import nn
from ..layers.conv_module import ConvModule, DepthwiseSeparableConvModule
from ..layers.csp_layer import CSPLayer


class YOLOXPAFPN(nn.Module):

    def __init__(self,
                 in_channels,
                 out_channels,
                 num_csp_blocks=3,
                 use_depthwise=False,
                 upsample_cfg=dict(scale_factor=2, mode='nearest'),
                 conv_cfg=None,
                 norm_cfg=dict(type='BN', momentum=0.03, eps=0.001),
                 act_cfg=dict(type='Swish'),
                 init_cfg=None):
        super().__init__()
        self.in_channels = tuple(in_channels)
        self.upsample_cfg = dict(upsample_cfg)
        kwargs = dict(conv_cfg=conv_cfg, norm_cfg=norm_cfg, act_cfg=act_cfg)
        conv = DepthwiseSeparableConvModule if use_depthwise else ConvModule
        self.reduce_layers = nn.ModuleList()
        self.top_down_blocks = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        self.bottom_up_blocks = nn.ModuleList()
        for i in range(len(in_channels) - 1, 0, -1):
            self.reduce_layers.append(
                ConvModule(in_channels[i], in_channels[i - 1], 1, **kwargs))
            self.top_down_blocks.append(
                CSPLayer(in_channels[i - 1] * 2,
                         in_channels[i - 1],
                         num_blocks=num_csp_blocks,
                         add_identity=False,
                         use_depthwise=use_depthwise,
                         **kwargs))
        for i in range(len(in_channels) - 1):
            self.downsamples.append(
                conv(in_channels[i],
                     in_channels[i],
                     3,
                     stride=2,
                     padding=1,
                     **kwargs))
            self.bottom_up_blocks.append(
                CSPLayer(in_channels[i] * 2,
                         in_channels[i + 1],
                         num_blocks=num_csp_blocks,
                         add_identity=False,
                         use_depthwise=use_depthwise,
                         **kwargs))
        self.out_convs = nn.ModuleList(
            [ConvModule(c, out_channels, 1, **kwargs) for c in in_channels])

    def execute(self, inputs):
        inner = [inputs[-1]]
        for i in range(len(inputs) - 1, 0, -1):
            index = len(inputs) - 1 - i
            high = self.reduce_layers[index](inner[0])
            inner[0] = high
            high = nn.interpolate(high, **self.upsample_cfg)
            inner.insert(
                0, self.top_down_blocks[index](jt.concat((high, inputs[i - 1]),
                                                         1)))
        outs = [inner[0]]
        for i in range(len(inputs) - 1):
            outs.append(self.bottom_up_blocks[i](jt.concat(
                (self.downsamples[i](outs[-1]), inner[i + 1]), 1)))
        return tuple(conv(x) for conv, x in zip(self.out_convs, outs))
