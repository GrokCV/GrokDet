import jittor as jt
from jittor import nn

from ..layers.conv_module import ConvModule


class FPN(nn.Module):
    """Feature Pyramid Network matching ``models/necks/fpn.py`` state_dict layout."""

    def __init__(self,
                 in_channels,
                 out_channels: int,
                 num_outs: int,
                 start_level: int = 0,
                 end_level: int = -1,
                 add_extra_convs=False,
                 relu_before_extra_convs: bool = False,
                 conv_cfg=None,
                 norm_cfg=None,
                 act_cfg=None,
                 upsample_cfg=None,
                 **kwargs) -> None:
        super().__init__()
        self.in_channels = list(in_channels)
        self.out_channels = int(out_channels)
        self.num_ins = len(self.in_channels)
        self.num_outs = int(num_outs)
        self.start_level = int(start_level)
        if end_level == -1 or end_level == self.num_ins - 1:
            self.backbone_end_level = self.num_ins
        else:
            self.backbone_end_level = int(end_level) + 1
        if isinstance(add_extra_convs, bool):
            self.add_extra_convs = 'on_input' if add_extra_convs else False
        else:
            self.add_extra_convs = add_extra_convs
        self.relu_before_extra_convs = bool(relu_before_extra_convs)
        self.upsample_cfg = dict(upsample_cfg or {'mode': 'nearest'})

        self.lateral_convs = nn.ModuleList()
        self.fpn_convs = nn.ModuleList()

        for i in range(self.start_level, self.backbone_end_level):
            self.lateral_convs.append(
                ConvModule(
                    self.in_channels[i],
                    self.out_channels,
                    1,
                    conv_cfg=conv_cfg,
                    norm_cfg=norm_cfg,
                    act_cfg=act_cfg))
            self.fpn_convs.append(
                ConvModule(
                    self.out_channels,
                    self.out_channels,
                    3,
                    padding=1,
                    conv_cfg=conv_cfg,
                    norm_cfg=norm_cfg,
                    act_cfg=act_cfg))

        extra_levels = self.num_outs - (self.backbone_end_level - self.start_level)
        if self.add_extra_convs and extra_levels >= 1:
            for i in range(extra_levels):
                if i == 0 and self.add_extra_convs == 'on_input':
                    in_ch = self.in_channels[self.backbone_end_level - 1]
                else:
                    in_ch = self.out_channels
                self.fpn_convs.append(
                    ConvModule(
                        in_ch,
                        self.out_channels,
                        3,
                        stride=2,
                        padding=1,
                        conv_cfg=conv_cfg,
                        norm_cfg=norm_cfg,
                        act_cfg=act_cfg))

    def init_weights(self) -> None:
        for mod in self.modules():
            if isinstance(mod, nn.Conv2d):
                jt.init.xavier_uniform_(mod.weight)
                if mod.bias is not None:
                    jt.init.constant_(mod.bias, 0.0)

    def execute(self, inputs):
        assert len(inputs) == self.num_ins, (
            f'FPN expected {self.num_ins} input levels, got {len(inputs)}')

        laterals = [
            conv(inputs[i + self.start_level])
            for i, conv in enumerate(self.lateral_convs)
        ]

        used_backbone_levels = len(laterals)
        for i in range(used_backbone_levels - 1, 0, -1):
            options = self.upsample_cfg.copy()
            if 'scale_factor' not in options:
                options['size'] = laterals[i - 1].shape[2:]
            laterals[i - 1] = laterals[i - 1] + nn.interpolate(laterals[i], **options)

        outs = [
            self.fpn_convs[i](laterals[i])
            for i in range(used_backbone_levels)
        ]

        if self.num_outs > len(outs):
            if not self.add_extra_convs:
                for _ in range(self.num_outs - len(outs)):
                    outs.append(nn.pool(outs[-1], kernel_size=1, op='maximum', stride=2))
            else:
                if self.add_extra_convs == 'on_input':
                    extra_source = inputs[self.backbone_end_level - 1]
                elif self.add_extra_convs == 'on_lateral':
                    extra_source = laterals[-1]
                elif self.add_extra_convs == 'on_output':
                    extra_source = outs[-1]
                else:
                    raise ValueError(
                        f'Unsupported add_extra_convs={self.add_extra_convs!r}')
                outs.append(self.fpn_convs[used_backbone_levels](extra_source))
                for i in range(used_backbone_levels + 1, self.num_outs):
                    src = nn.relu(outs[-1]) if self.relu_before_extra_convs else outs[-1]
                    outs.append(self.fpn_convs[i](src))
        return tuple(outs)
