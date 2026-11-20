import jittor as jt
from jittor import nn
from jittor.models.resnet import resnet50
from ..options import require_options


class ResNet(nn.Module):

    def __init__(self, depth, init_cfg=None, **kwargs):
        require_options(
            dict(depth=depth, **kwargs),
            dict(type='ResNet',
                 depth=50,
                 num_stages=4,
                 out_indices=(0, 1, 2, 3),
                 frozen_stages=1,
                 norm_eval=True,
                 style='caffe',
                 norm_cfg=dict(type='BN', requires_grad=False)))
        self.net = resnet50()
        del self.net.fc
        for layer in (self.net.layer2, self.net.layer3, self.net.layer4):
            layer[0].conv1.stride = (2, 2)
            layer[0].conv2.stride = (1, 1)
        self.init_cfg = init_cfg
        self.freeze()

    def freeze(self):
        for mod in self.net.modules():
            if isinstance(mod, nn.BatchNorm):
                mod.eval()
        for mod in (self.net.conv1, self.net.layer1):
            mod.eval()

    def init_weights(self):
        if self.init_cfg:
            path = self.init_cfg['checkpoint']
            if path == 'open-mmlab://detectron/resnet50_caffe':
                path = 'https://download.openmmlab.com/pretrain/third_party/resnet50_caffe-788b5fa3.pth'
            weights = jt.load(path)
            weights = weights.get('state_dict', weights)
            expected = self.net.state_dict()
            for name, param in expected.items():
                if name not in weights or tuple(weights[name].shape) != tuple(
                        param.shape):
                    raise ValueError(
                        f'Incompatible backbone checkpoint at {name}')
            self.net.load_parameters({key: weights[key] for key in expected})

    def execute(self, x):
        net = self.net
        x = net.layer1(net.maxpool(net.relu(net.bn1(net.conv1(x)))))
        c3 = net.layer2(x)
        c4 = net.layer3(c3)
        return c3, c4, net.layer4(c4)
