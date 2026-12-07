"""Image data preprocessor for ReID models on the Jittor backend."""

import jittor as jt
from jittor import nn
import numpy as np

from .data_preprocessor import BaseDataPreprocessor


class ReIDDataPreprocessor(BaseDataPreprocessor):
    """Data preprocessor matching ``models/data_preprocessors/reid_data_preprocessor.py``."""

    def __init__(self,
                 mean=None,
                 std=None,
                 pad_size_divisor: int = 1,
                 pad_value: float = 0.0,
                 to_rgb: bool = False,
                 bgr_to_rgb: bool = False,
                 rgb_to_bgr: bool = False,
                 **kwargs) -> None:
        super().__init__()
        if (to_rgb or bgr_to_rgb) and rgb_to_bgr:
            raise ValueError('Only one channel conversion may be enabled')
        self._mean = (
            jt.array(np.asarray(mean, np.float32)).reshape(1, -1, 1, 1).stop_grad()
            if mean is not None else None
        )
        self._std = (
            jt.array(np.asarray(std, np.float32)).reshape(1, -1, 1, 1).stop_grad()
            if std is not None else None
        )
        self.divisor = max(1, int(pad_size_divisor))
        self.pad_value = float(pad_value)
        self.reverse = bool(to_rgb or bgr_to_rgb or rgb_to_bgr)

    def execute(self, data, training=False):
        data = super().execute(data, training=training)
        if not isinstance(data, dict) or 'inputs' not in data:
            return data
        inputs = data['inputs']
        if isinstance(inputs, (list, tuple)):
            h = max(int(im.shape[-2]) for im in inputs)
            w = max(int(im.shape[-1]) for im in inputs)
            h = (h + self.divisor - 1) // self.divisor * self.divisor
            w = (w + self.divisor - 1) // self.divisor * self.divisor
            padded = []
            for im in inputs:
                var = im if isinstance(im, jt.Var) else jt.array(im)
                var = var.float32()
                pad_right, pad_bottom = w - var.shape[-1], h - var.shape[-2]
                if pad_right > 0 or pad_bottom > 0:
                    var = nn.pad(var, (0, pad_right, 0, pad_bottom), value=self.pad_value)
                padded.append(var)
            inputs = jt.stack(padded, dim=0)
        else:
            inputs = inputs.float32()
            h = (inputs.shape[-2] + self.divisor - 1) // self.divisor * self.divisor
            w = (inputs.shape[-1] + self.divisor - 1) // self.divisor * self.divisor
            pad_right, pad_bottom = w - inputs.shape[-1], h - inputs.shape[-2]
            if pad_right > 0 or pad_bottom > 0:
                inputs = nn.pad(inputs, (0, pad_right, 0, pad_bottom), value=self.pad_value)

        if self.reverse and inputs.shape[-3] == 3:
            inputs = inputs[..., [2, 1, 0], :, :]
        if self._mean is not None:
            inputs = inputs - self._mean
        if self._std is not None:
            inputs = inputs / self._std
        return {**data, 'inputs': inputs}
