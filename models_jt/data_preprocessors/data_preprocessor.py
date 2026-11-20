import jittor as jt
from jittor import nn
import numpy as np


class BaseDataPreprocessor(nn.Module):
    """Minimal data preprocessor that converts NumPy inputs to ``jt.Var``."""

    def execute(self, data, training=False):
        if isinstance(data, dict) and 'inputs' in data:
            inputs = data['inputs']
            if isinstance(inputs, np.ndarray):
                data = {**data, 'inputs': jt.array(inputs)}
            elif isinstance(inputs, (list, tuple)) and inputs and isinstance(
                    inputs[0], np.ndarray):
                data = {**data, 'inputs': jt.array(np.stack(inputs, axis=0))}
        return data


class DetDataPreprocessor(nn.Module):
    """Pad, normalize, and convert detection image batches to ``jt.Var``."""

    def __init__(self,
                 mean=None,
                 std=None,
                 pad_size_divisor: int = 1,
                 bgr_to_rgb: bool = False):
        super().__init__()
        self.mean = (np.asarray(mean, np.float32)[:, None, None]
                     if mean is not None else None)
        self.std = (np.asarray(std, np.float32)[:, None, None]
                    if std is not None else None)
        self.divisor = max(1, int(pad_size_divisor))
        self.reverse = bool(bgr_to_rgb)

    def execute(self, data, training=False):
        images = data['inputs']
        samples = data['data_samples']
        if isinstance(images, np.ndarray) and images.ndim == 4:
            images = [images[i] for i in range(images.shape[0])]
        elif isinstance(images, np.ndarray) and images.ndim == 3:
            images = [images]

        channels = int(images[0].shape[0])
        h, w = np.max([im.shape[1:] for im in images], axis=0)
        h = int(((h + self.divisor - 1) // self.divisor) * self.divisor)
        w = int(((w + self.divisor - 1) // self.divisor) * self.divisor)

        batch = np.zeros((len(images), channels, h, w), dtype=np.float32)
        for dest, im, sample in zip(batch, images, samples):
            arr = im[::-1] if (self.reverse and channels == 3) else im
            arr = arr.astype(np.float32, copy=False)
            if self.mean is not None:
                arr = arr - self.mean
            if self.std is not None:
                arr = arr / self.std
            dest[:, :im.shape[1], :im.shape[2]] = arr
            sample.set_metainfo(dict(batch_input_shape=(h, w)))
        return dict(inputs=jt.array(batch), data_samples=samples)
