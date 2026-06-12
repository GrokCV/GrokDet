import torch
import torch.nn as nn
import torch.nn.functional as F


class CDCConv2d(nn.Module):
    """Central Difference Convolution (CDC).

    Implements a drop-in replacement for nn.Conv2d:
        y = Conv(x, W, b) - theta * Conv(x, sum_spatial(W), None)

    Notes:
    - When kernel_size == 1 or theta == 0, this degenerates to a normal Conv2d.
    - The difference term uses a 1x1 kernel with padding=0 to keep output size.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size,
        stride=1,
        padding=0,
        dilation=1,
        groups=1,
        bias=True,
        theta: float = 0.5,
    ):
        super().__init__()
        self.theta = float(theta)
        self.conv = nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
            bias=bias,
        )

    @property
    def weight(self):
        return self.conv.weight

    @property
    def bias(self):
        return self.conv.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.conv(x)

        if self.theta == 0.0:
            return y

        kh, kw = self.conv.kernel_size
        if kh == 1 and kw == 1:
            return y

        # sum over spatial dims -> 1x1 kernel
        kernel_diff = self.conv.weight.sum(dim=(2, 3), keepdim=True)

        # difference term: no bias, padding=0 to keep HxW for 1x1 conv
        y_diff = F.conv2d(
            x,
            kernel_diff,
            bias=None,
            stride=self.conv.stride,
            padding=0,
            dilation=1,
            groups=self.conv.groups,
        )

        return y - self.theta * y_diff
