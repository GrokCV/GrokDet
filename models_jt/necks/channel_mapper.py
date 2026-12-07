"""ChannelMapper neck in native Jittor matching ``models/necks/channel_mapper.py``."""

import jittor as jt
from jittor import nn

from ..layers.conv_module import ConvModule


class ChannelMapper(nn.Module):
    """Project multi-scale backbone features to a uniform channel dimension."""

    def __init__(self,
                 in_channels,
                 out_channels: int = 256,
                 kernel_size: int = 3,
                 conv_cfg=None,
                 norm_cfg=None,
                 act_cfg=dict(type='ReLU'),
                 bias='auto',
                 num_outs=None,
                 **kwargs) -> None:
        super().__init__()
        self.in_channels = list(in_channels)
        self.out_channels = int(out_channels)
        self.num_outs = len(self.in_channels) if num_outs is None else int(num_outs)
        ks = int(kernel_size)

        self.convs = nn.ModuleList([
            ConvModule(
                c,
                self.out_channels,
                ks,
                stride=1,
                padding=(ks - 1) // 2,
                conv_cfg=conv_cfg,
                norm_cfg=norm_cfg,
                act_cfg=act_cfg,
                bias=bias)
            for c in self.in_channels
        ])
        self.extra_convs = None
        if self.num_outs > len(self.in_channels):
            extra = []
            for i in range(len(self.in_channels), self.num_outs):
                in_ch = self.in_channels[-1] if i == len(self.in_channels) else self.out_channels
                extra.append(
                    ConvModule(
                        in_ch,
                        self.out_channels,
                        3,
                        stride=2,
                        padding=1,
                        conv_cfg=conv_cfg,
                        norm_cfg=norm_cfg,
                        act_cfg=act_cfg,
                        bias=bias))
            self.extra_convs = nn.ModuleList(extra)

    def init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                jt.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    jt.init.constant_(module.bias, 0.0)

    def execute(self, features):
        outs = [conv(x) for conv, x in zip(self.convs, features)]
        if self.extra_convs is not None:
            for i, conv in enumerate(self.extra_convs):
                src = features[-1] if i == 0 else outs[-1]
                outs.append(conv(src))
        return tuple(outs)
