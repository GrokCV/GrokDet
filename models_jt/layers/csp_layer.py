# Copyright (c) OpenMMLab. All rights reserved.
"""Native Jittor CSP blocks used by YOLOX."""
import jittor as jt
from jittor import nn
from .conv_module import ConvModule, DepthwiseSeparableConvModule


class DarknetBottleneck(nn.Module):

    def __init__(self,
                 in_channels,
                 out_channels,
                 expansion=0.5,
                 add_identity=True,
                 use_depthwise=False,
                 **kwargs):
        super().__init__()
        hidden = int(out_channels * expansion)
        conv = DepthwiseSeparableConvModule if use_depthwise else ConvModule
        self.conv1 = ConvModule(in_channels, hidden, 1, **kwargs)
        self.conv2 = conv(hidden, out_channels, 3, padding=1, **kwargs)
        self.add_identity = add_identity and in_channels == out_channels

    def execute(self, x):
        out = self.conv2(self.conv1(x))
        return out + x if self.add_identity else out


class CSPLayer(nn.Module):

    def __init__(self,
                 in_channels,
                 out_channels,
                 expand_ratio=0.5,
                 num_blocks=1,
                 add_identity=True,
                 use_depthwise=False,
                 **kwargs):
        super().__init__()
        hidden = int(out_channels * expand_ratio)
        self.main_conv = ConvModule(in_channels, hidden, 1, **kwargs)
        self.short_conv = ConvModule(in_channels, hidden, 1, **kwargs)
        self.final_conv = ConvModule(2 * hidden, out_channels, 1, **kwargs)
        self.blocks = nn.Sequential(*[
            DarknetBottleneck(hidden, hidden, 1., add_identity, use_depthwise,
                              **kwargs) for _ in range(num_blocks)
        ])

    def execute(self, x):
        return self.final_conv(
            jt.concat((self.blocks(self.main_conv(x)), self.short_conv(x)),
                      dim=1))
