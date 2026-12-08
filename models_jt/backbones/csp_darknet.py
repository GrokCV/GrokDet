# Copyright (c) OpenMMLab. All rights reserved.
"""CSPDarknet with parameter names matching MMDetection's YOLOX checkpoints."""
import jittor as jt
from jittor import nn
from ..layers.conv_module import ConvModule, DepthwiseSeparableConvModule
from ..layers.csp_layer import CSPLayer


class Focus(nn.Module):

    def __init__(self, in_channels, out_channels, kernel_size=3, **kwargs):
        super().__init__()
        self.conv = ConvModule(in_channels * 4,
                               out_channels,
                               kernel_size,
                               padding=kernel_size // 2,
                               **kwargs)

    def execute(self, x):
        return self.conv(
            jt.concat((x[..., ::2, ::2], x[..., 1::2, ::2], x[..., ::2, 1::2],
                       x[..., 1::2, 1::2]),
                      dim=1))


class SPPBottleneck(nn.Module):

    def __init__(self, channels, kernel_sizes=(5, 9, 13), **kwargs):
        super().__init__()
        hidden = channels // 2
        self.conv1 = ConvModule(channels, hidden, 1, **kwargs)
        self.kernel_sizes = tuple(kernel_sizes)
        self.poolings = nn.ModuleList(
            [nn.MaxPool2d(k, stride=1, padding=0) for k in kernel_sizes])
        self.conv2 = ConvModule(hidden * (len(kernel_sizes) + 1), channels, 1,
                                **kwargs)

    def execute(self, x):
        x = self.conv1(x)
        # Jittor rejects kernels larger than the unpadded input. Explicit
        # negative-infinity padding also supports small multi-scale batches.
        pooled = [
            pool(nn.pad(x, (k // 2, ) * 4, value=float('-inf')))
            for k, pool in zip(self.kernel_sizes, self.poolings)
        ]
        return self.conv2(jt.concat([x] + pooled, dim=1))


class CSPDarknet(nn.Module):
    arch_settings = {
        'P5': [(64, 128, 3, True, False), (128, 256, 9, True, False),
               (256, 512, 9, True, False), (512, 1024, 3, False, True)],
        'P6': [(64, 128, 3, True, False), (128, 256, 9, True, False),
               (256, 512, 9, True, False), (512, 768, 3, True, False),
               (768, 1024, 3, False, True)]
    }

    def __init__(self,
                 arch='P5',
                 deepen_factor=1.,
                 widen_factor=1.,
                 out_indices=(2, 3, 4),
                 frozen_stages=-1,
                 use_depthwise=False,
                 arch_ovewrite=None,
                 spp_kernal_sizes=(5, 9, 13),
                 conv_cfg=None,
                 norm_cfg=dict(type='BN', momentum=0.03, eps=0.001),
                 act_cfg=dict(type='Swish'),
                 norm_eval=False,
                 init_cfg=None):
        super().__init__()
        setting = arch_ovewrite or self.arch_settings[arch]
        if not set(out_indices).issubset(range(len(setting) + 1)):
            raise ValueError(
                'CSPDarknet out_indices are outside the selected architecture')
        self.out_indices = tuple(out_indices)
        self.frozen_stages, self.norm_eval = frozen_stages, norm_eval
        self.init_cfg = init_cfg
        kwargs = dict(conv_cfg=conv_cfg, norm_cfg=norm_cfg, act_cfg=act_cfg)
        self.stem = Focus(3, int(setting[0][0] * widen_factor), **kwargs)
        self.layers = ['stem']
        conv = DepthwiseSeparableConvModule if use_depthwise else ConvModule
        for i, (inc, outc, blocks, residual, spp) in enumerate(setting):
            inc, outc = int(inc * widen_factor), int(outc * widen_factor)
            stage = [conv(inc, outc, 3, stride=2, padding=1, **kwargs)]
            if spp:
                stage.append(SPPBottleneck(outc, spp_kernal_sizes, **kwargs))
            stage.append(
                CSPLayer(outc,
                         outc,
                         num_blocks=max(round(blocks * deepen_factor), 1),
                         add_identity=residual,
                         use_depthwise=use_depthwise,
                         **kwargs))
            name = f'stage{i + 1}'
            setattr(self, name, nn.Sequential(*stage))
            self.layers.append(name)
        self.freeze()

    def freeze(self):
        for name in self.layers[:self.frozen_stages + 1]:
            getattr(self, name).eval()
        if self.norm_eval:
            for module in self.modules():
                if isinstance(module, nn.BatchNorm):
                    module.is_train = False

    def init_weights(self):
        if self.init_cfg and self.init_cfg.get('type') == 'Pretrained':
            from backends.jittor_backend import load_checkpoint
            load_checkpoint(self, self.init_cfg['checkpoint'], strict=True)

    def execute(self, x):
        outs = []
        for i, name in enumerate(self.layers):
            x = getattr(self, name)(x)
            if i in self.out_indices:
                outs.append(x)
        return tuple(outs)
