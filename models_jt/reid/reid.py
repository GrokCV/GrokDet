# Copyright (c) OpenMMLab. All rights reserved.
"""Tracktor ResNet50 ReID feature inference implemented entirely in Jittor."""
import jittor as jt
from jittor import nn

from models_jt.backbones.resnet import ResNet


class GlobalAveragePooling(nn.Module):
    def __init__(self, kernel_size=None, stride=None):
        self.kernel_size = tuple(kernel_size) if kernel_size else None
        self.stride = stride

    def execute(self, features):
        outputs = []
        for feature in features:
            if self.kernel_size is None or tuple(feature.shape[-2:]) == self.kernel_size:
                out = feature.mean((2, 3))
            else:
                out = nn.avg_pool2d(feature, self.kernel_size, self.stride).flatten(1)
            outputs.append(out)
        return tuple(outputs)


class FcModule(nn.Module):
    def __init__(self, in_channels, out_channels):
        self.fc = nn.Linear(in_channels, out_channels)
        self.bn = nn.BatchNorm1d(out_channels)

    def execute(self, x):
        return nn.relu(self.bn(self.fc(x)))


class LinearReIDHead(nn.Module):
    def __init__(self, num_fcs=1, in_channels=2048, fc_channels=1024,
                 out_channels=128, norm_cfg=None, act_cfg=None,
                 num_classes=None, loss_cls=None, loss_triplet=None, **kwargs):
        if norm_cfg and norm_cfg.get('type') != 'BN1d':
            raise ValueError('The Tracktor port requires BN1d')
        if act_cfg and act_cfg.get('type') != 'ReLU':
            raise ValueError('The Tracktor port requires ReLU')
        self.out_channels = out_channels
        self.fcs = nn.Sequential(*[
            FcModule(in_channels if i == 0 else fc_channels, fc_channels)
            for i in range(num_fcs)])
        self.fc_out = nn.Linear(fc_channels if num_fcs else in_channels, out_channels)

    def execute(self, features):
        return self.fc_out(self.fcs(features[-1]))


class BaseReID(nn.Module):
    def __init__(self, backbone, neck, head, data_preprocessor=None, init_cfg=None):
        cfg = dict(backbone)
        if cfg.pop('type', 'ResNet') != 'ResNet':
            raise ValueError('Only ResNet ReID is supported')
        self.backbone = ResNet(**cfg)
        cfg = dict(neck)
        if cfg.pop('type', 'GlobalAveragePooling') != 'GlobalAveragePooling':
            raise ValueError('Only GlobalAveragePooling is supported')
        self.neck = GlobalAveragePooling(**cfg)
        cfg = dict(head)
        if cfg.pop('type', 'LinearReIDHead') != 'LinearReIDHead':
            raise ValueError('Only LinearReIDHead is supported')
        self.head = LinearReIDHead(**cfg)
        self.init_cfg = init_cfg
        self._is_init = False
        self.load_report = None

    def init_weights(self):
        if self._is_init:
            return
        if self.init_cfg and self.init_cfg.get('checkpoint'):
            self.load_feature_weights(self.init_cfg['checkpoint'])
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
        allowed = lambda k: k.endswith('num_batches_tracked') or k.startswith(('head.bn.', 'head.classifier.'))
        if any(not allowed(k) for k in ignored):
            raise ValueError(f'Unexpected unused ReID weights: {ignored}')
        self.load_report = dict(checkpoint=str(path), loaded=len(used), ignored=ignored)
        return self.load_report

    def execute(self, inputs, data_samples=None, mode='tensor'):
        if mode != 'tensor':
            raise NotImplementedError('The MOT17 ReID migration supports embedding inference')
        return self.head(self.neck(self.backbone(inputs)))
