"""ChannelMapper neck in native Jittor matching ``models/necks/channel_mapper.py``."""

import jittor as jt
from jittor import nn


class _ConvNormAct(nn.Module):
    """Single Conv(+Norm)(+Act) block preserving MMCV ConvModule state_dict keys."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int,
                 stride: int = 1, norm_cfg=None, act_cfg=None, bias='auto'):
        super().__init__()
        use_bias = (norm_cfg is None) if bias == 'auto' else bool(bias)
        self.conv = nn.Conv2d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=(kernel_size - 1) // 2, bias=use_bias)
        self.norm_name = None
        if norm_cfg is not None:
            norm_type = norm_cfg.get('type', 'GN')
            if norm_type == 'GN':
                self.gn = nn.GroupNorm(int(norm_cfg.get('num_groups', 32)), out_channels)
                self.norm_name = 'gn'
            elif norm_type == 'BN':
                self.bn = nn.BatchNorm(out_channels)
                self.norm_name = 'bn'
            else:
                raise ValueError(f'Unsupported ChannelMapper norm_cfg: {norm_cfg!r}')
        self.act_type = act_cfg.get('type') if isinstance(act_cfg, dict) else None

    def execute(self, x: jt.Var) -> jt.Var:
        x = self.conv(x)
        if self.norm_name is not None:
            x = getattr(self, self.norm_name)(x)
        if self.act_type == 'ReLU':
            x = nn.relu(x)
        return x


class ChannelMapper(nn.Module):
    """Project multi-scale backbone features to a uniform channel dimension."""

    def __init__(self,
                 in_channels,
                 out_channels: int = 256,
                 kernel_size: int = 3,
                 norm_cfg=None,
                 act_cfg=dict(type='ReLU'),
                 bias='auto',
                 num_outs=None,
                 **kwargs) -> None:
        super().__init__()
        self.in_channels = list(in_channels)
        self.out_channels = int(out_channels)
        self.num_outs = len(self.in_channels) if num_outs is None else int(num_outs)

        self.convs = nn.ModuleList([
            _ConvNormAct(c, self.out_channels, int(kernel_size), stride=1,
                         norm_cfg=norm_cfg, act_cfg=act_cfg, bias=bias)
            for c in self.in_channels
        ])
        self.extra_convs = None
        if self.num_outs > len(self.in_channels):
            extra = []
            for i in range(len(self.in_channels), self.num_outs):
                in_ch = self.in_channels[-1] if i == len(self.in_channels) else self.out_channels
                extra.append(
                    _ConvNormAct(in_ch, self.out_channels, 3, stride=2,
                                 norm_cfg=norm_cfg, act_cfg=act_cfg, bias=bias))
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
