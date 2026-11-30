import jittor as jt
from jittor import nn
from jittor.models.resnet import resnet18, resnet34, resnet50, resnet101

_RESNET_BUILDERS = {
    18: resnet18,
    34: resnet34,
    50: resnet50,
    101: resnet101,
}

_OPENMMLAB_URLS = {
    'torchvision://resnet50':
        'https://download.pytorch.org/models/resnet50-0676ba61.pth',
    'open-mmlab://detectron/resnet50_caffe':
        'https://download.openmmlab.com/pretrain/third_party/resnet50_caffe-788b5fa3.pth',
    'open-mmlab://detectron/resnet101_caffe':
        'https://download.openmmlab.com/pretrain/third_party/resnet101_caffe-3ad79236.pth',
}


class ResNet(nn.Module):
    """Jittor ResNet backbone compatible with GrokDet/MMDet configs."""

    def __init__(self,
                 depth: int = 50,
                 num_stages: int = 4,
                 out_indices=(0, 1, 2, 3),
                 frozen_stages: int = -1,
                 norm_cfg=None,
                 norm_eval: bool = True,
                 style: str = 'pytorch',
                 init_cfg=None,
                 **kwargs) -> None:
        super().__init__()
        if depth not in _RESNET_BUILDERS:
            raise ValueError(
                f'Unsupported ResNet depth {depth}. Supported: {sorted(_RESNET_BUILDERS)}')
        if num_stages != 4:
            raise ValueError(f'Only num_stages=4 is supported, got {num_stages}')
        if style not in ('pytorch', 'caffe'):
            raise ValueError(f'Unsupported ResNet style {style!r}')

        self.depth = depth
        self.out_indices = tuple(out_indices)
        self.frozen_stages = int(frozen_stages)
        self.norm_eval = bool(norm_eval)
        self.norm_requires_grad = (norm_cfg or {}).get('requires_grad', True)
        self.style = style
        self.init_cfg = init_cfg

        self.net = _RESNET_BUILDERS[depth]()
        if hasattr(self.net, 'fc'):
            del self.net.fc

        if style == 'caffe' and depth >= 50:
            for layer in (self.net.layer2, self.net.layer3, self.net.layer4):
                layer[0].conv1.stride = (2, 2)
                layer[0].conv2.stride = (1, 1)

        self.freeze()

    def freeze(self) -> None:
        for mod in self.net.modules():
            if isinstance(mod, nn.BatchNorm):
                # Module.eval() also freezes affine parameters in Jittor.
                # MMDetection controls running statistics and affine gradients separately.
                if self.norm_eval:
                    mod.is_train = False
                if not self.norm_requires_grad:
                    mod.weight.stop_grad()
                    mod.bias.stop_grad()
        if self.frozen_stages >= 0:
            self.net.conv1.eval()
            self.net.bn1.eval()
        stages = (self.net.layer1, self.net.layer2, self.net.layer3,
                  self.net.layer4)
        for i in range(min(self.frozen_stages, len(stages))):
            stages[i].eval()

    def train(self):
        super().train()
        self.freeze()
        return self

    def init_weights(self) -> None:
        if not self.init_cfg:
            return
        checkpoint = self.init_cfg.get('checkpoint')
        if not checkpoint:
            return
        if checkpoint.startswith('jittor://'):
            pretrained = _RESNET_BUILDERS[self.depth](pretrained=True)
            if hasattr(pretrained, 'fc'):
                del pretrained.fc
            self.net.load_parameters(pretrained.state_dict())
            return

        weights = jt.load(_OPENMMLAB_URLS.get(checkpoint, checkpoint))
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
        x = net.maxpool(net.relu(net.bn1(net.conv1(x))))
        outs = []
        for idx, stage in enumerate((net.layer1, net.layer2, net.layer3,
                                     net.layer4)):
            x = stage(x)
            if idx in self.out_indices:
                outs.append(x)
        return tuple(outs)
