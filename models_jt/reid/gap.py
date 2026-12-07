# Copyright (c) OpenMMLab. All rights reserved.
"""Global Average Pooling neck for ReID on the Jittor backend."""

import jittor as jt
from jittor import nn


class GlobalAveragePooling(nn.Module):
    """Global Average Pooling neck matching ``models/reid/gap.py``."""

    def __init__(self, kernel_size=None, stride=None) -> None:
        super().__init__()
        self.kernel_size = (
            (kernel_size, kernel_size) if isinstance(kernel_size, int)
            else (tuple(kernel_size) if kernel_size is not None else None)
        )
        self.stride = stride
        if self.kernel_size is None and stride is None:
            self.gap = nn.AdaptiveAvgPool2d((1, 1))
        else:
            self.gap = nn.AvgPool2d(self.kernel_size, stride=stride)

    def _pool(self, x: jt.Var) -> jt.Var:
        # Jittor's Pool enforces strict `size > kernel_size`; fall back to mean
        # when the input spatial shape matches the pooling kernel exactly.
        if self.kernel_size is not None and tuple(x.shape[-2:]) == self.kernel_size:
            return x.mean((2, 3))
        return self.gap(x).flatten(1)

    def execute(self, inputs):
        if isinstance(inputs, tuple):
            return tuple(self._pool(x) for x in inputs)
        if isinstance(inputs, jt.Var):
            return self._pool(inputs)
        raise TypeError('neck inputs should be tuple or jt.Var')
