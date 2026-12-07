"""Learnable scalar multiplier matching MMCV ``Scale``."""

import jittor as jt
from jittor import nn


class Scale(nn.Module):
    """A learnable scale parameter matching ``mmcv.cnn.Scale`` state_dict keys."""

    def __init__(self, scale: float = 1.0) -> None:
        super().__init__()
        self.scale = jt.array([float(scale)], dtype='float32')

    def execute(self, x: jt.Var) -> jt.Var:
        return x * self.scale
