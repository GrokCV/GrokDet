import jittor as jt
from jittor import nn
import numpy as np


class TrackDataPreprocessor(nn.Module):
    """BGR conversion, normalization and padding for N,T,C,H,W MOT input."""
    def __init__(self, mean=None, std=None, bgr_to_rgb=False, rgb_to_bgr=False,
                 pad_size_divisor=1, pad_value=0, use_det_processor=False,
                 batch_augments=None, **kwargs):
        if bgr_to_rgb and rgb_to_bgr:
            raise ValueError('Only one channel conversion may be enabled')
        if (mean is None) != (std is None):
            raise ValueError('mean and std must be supplied together')
        self.mean = mean
        self.std = std
        self.reverse = bgr_to_rgb or rgb_to_bgr
        self.divisor = pad_size_divisor
        self.pad_value = pad_value

    def execute(self, data, training=False):
        if training:
            raise NotImplementedError('This migration provides MOT inference')
        images, samples = data['inputs'], data['data_samples']
        h = max(int(im.shape[-2]) for im in images)
        w = max(int(im.shape[-1]) for im in images)
        h = (h + self.divisor - 1) // self.divisor * self.divisor
        w = (w + self.divisor - 1) // self.divisor * self.divisor
        outputs = []
        for im, sample in zip(images, samples):
            im = jt.array(im) if isinstance(im, np.ndarray) else im
            im = im.float32()
            if self.reverse:
                im = im[:, [2, 1, 0]]
            if self.mean is not None:
                im = (im - jt.array(self.mean).float32().reshape(1, 3, 1, 1))
                im = im / jt.array(self.std).float32().reshape(1, 3, 1, 1)
            im = nn.pad(im, (0, w - im.shape[-1], 0, h - im.shape[-2]), value=self.pad_value)
            outputs.append(im)
            for frame in sample.video_data_samples:
                frame.set_metainfo(dict(batch_input_shape=(h, w), pad_shape=(h, w)))
        return dict(inputs=jt.stack(outputs), data_samples=samples)
