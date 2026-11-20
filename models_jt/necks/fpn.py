import jittor as jt
from jittor import nn
from ..options import require_options


class FPN(nn.Module):

    def __init__(self, in_channels, out_channels, **kwargs):
        require_options(
            kwargs,
            dict(type='FPN',
                 start_level=1,
                 add_extra_convs='on_output',
                 num_outs=5,
                 relu_before_extra_convs=True))
        self.laterals = nn.ModuleList(
            [nn.Conv(c, out_channels, 1) for c in in_channels[1:]])
        self.outputs = nn.ModuleList([
            nn.Conv(out_channels,
                    out_channels,
                    3,
                    stride=1 if i < 3 else 2,
                    padding=1) for i in range(5)
        ])

    def init_weights(self):
        for conv in (*self.laterals, *self.outputs):
            jt.init.xavier_uniform_(conv.weight)
            jt.init.constant_(conv.bias, 0.)

    def execute(self, features):
        levels = [conv(x) for conv, x in zip(self.laterals, features)]
        for i in (1, 0):
            levels[i] = levels[i] + nn.interpolate(
                levels[i + 1], size=levels[i].shape[2:], mode='nearest')
        out = [self.outputs[i](x) for i, x in enumerate(levels)]
        out.append(self.outputs[3](out[-1]))
        out.append(self.outputs[4](nn.relu(out[-1])))
        return out
