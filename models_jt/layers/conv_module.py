"""Unified Conv(+Norm)(+Act) block matching MMCV ``ConvModule`` state_dict keys."""

from typing import Optional, Tuple, Union

import jittor as jt
from jittor import nn


def build_norm_layer(norm_cfg: dict, num_features: int) -> Tuple[str, nn.Module]:
    """Build a Jittor normalization layer and return ``(abbr_name, module)``."""
    cfg = dict(norm_cfg)
    norm_type = cfg.pop('type')
    requires_grad = cfg.pop('requires_grad', True)
    if norm_type == 'GN':
        num_groups = int(cfg.pop('num_groups', 32))
        layer = nn.GroupNorm(num_groups, num_features, **cfg)
        name = 'gn'
    elif norm_type in ('BN', 'BN2d', 'SyncBN'):
        layer = nn.BatchNorm2d(num_features, **cfg)
        name = 'bn'
    elif norm_type == 'BN1d':
        layer = nn.BatchNorm1d(num_features, **cfg)
        name = 'bn'
    elif norm_type == 'LN':
        layer = nn.LayerNorm(num_features, **cfg)
        name = 'ln'
    else:
        raise ValueError(f'Unsupported Jittor norm_cfg type: {norm_type!r}')
    if not requires_grad:
        for param in layer.parameters():
            param.stop_grad()
    return name, layer


def build_activation_layer(act_cfg: dict) -> nn.Module:
    """Build a Jittor activation layer from an MMCV-style ``act_cfg`` dict."""
    cfg = dict(act_cfg)
    act_type = cfg.pop('type')
    cfg.pop('inplace', None)
    if act_type == 'ReLU':
        return nn.ReLU()
    if act_type == 'LeakyReLU':
        return nn.LeakyReLU(scale=float(cfg.get('negative_slope', 0.01)))
    if act_type == 'GELU':
        return nn.GELU()
    if act_type in ('SiLU', 'Swish'):
        return nn.SiLU()
    if act_type == 'Sigmoid':
        return nn.Sigmoid()
    if act_type == 'Tanh':
        return nn.Tanh()
    raise ValueError(f'Unsupported Jittor act_cfg type: {act_type!r}')


class ConvModule(nn.Module):
    """Conv2d + optional Norm + optional Activation preserving MMCV key layout."""

    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 kernel_size: Union[int, Tuple[int, int]],
                 stride: Union[int, Tuple[int, int]] = 1,
                 padding: Union[int, Tuple[int, int]] = 0,
                 dilation: Union[int, Tuple[int, int]] = 1,
                 groups: int = 1,
                 bias: Union[bool, str] = 'auto',
                 conv_cfg: Optional[dict] = None,
                 norm_cfg: Optional[dict] = None,
                 act_cfg: Optional[dict] = dict(type='ReLU'),
                 inplace: bool = True,
                 order: Tuple[str, ...] = ('conv', 'norm', 'act'),
                 **kwargs) -> None:
        super().__init__()
        if conv_cfg is not None and conv_cfg.get('type', 'Conv2d') not in ('Conv', 'Conv2d'):
            raise ValueError(f'Unsupported Jittor conv_cfg: {conv_cfg!r}')
        self.with_norm = norm_cfg is not None
        self.with_activation = act_cfg is not None
        self.order = tuple(order)
        if bias == 'auto':
            bias = not self.with_norm
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
            bias=bool(bias))
        self.norm_name = None
        if self.with_norm:
            norm_channels = out_channels if self.order.index('norm') > self.order.index('conv') else in_channels
            self.norm_name, norm_layer = build_norm_layer(norm_cfg, norm_channels)
            setattr(self, self.norm_name, norm_layer)
        self.activate = build_activation_layer(act_cfg) if self.with_activation else None

    @property
    def norm(self) -> Optional[nn.Module]:
        return getattr(self, self.norm_name) if self.norm_name is not None else None

    def execute(self, x: jt.Var, activate: bool = True, norm: bool = True) -> jt.Var:
        for layer in self.order:
            if layer == 'conv':
                x = self.conv(x)
            elif layer == 'norm' and norm and self.with_norm:
                x = self.norm(x)
            elif layer == 'act' and activate and self.with_activation:
                x = self.activate(x)
        return x


class DepthwiseSeparableConvModule(nn.Module):
    """Depthwise + pointwise blocks with MMCV-compatible parameter names."""
    def __init__(self, in_channels, out_channels, kernel_size, stride=1,
                 padding=0, **kwargs):
        super().__init__()
        self.depthwise_conv = ConvModule(in_channels, in_channels, kernel_size,
                                         stride=stride, padding=padding,
                                         groups=in_channels, **kwargs)
        self.pointwise_conv = ConvModule(in_channels, out_channels, 1, **kwargs)

    def execute(self, x):
        return self.pointwise_conv(self.depthwise_conv(x))
