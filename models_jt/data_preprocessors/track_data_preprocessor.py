import jittor as jt
from jittor import nn
import numpy as np

from .data_preprocessor import BaseDataPreprocessor, DetDataPreprocessor


class TrackDataPreprocessor(BaseDataPreprocessor):
    """BGR conversion, normalization and padding for N,T,C,H,W MOT input."""

    def __init__(self, mean=None, std=None, bgr_to_rgb=False, rgb_to_bgr=False,
                 pad_size_divisor=1, pad_value=0, use_det_processor=False,
                 batch_augments=None, **kwargs):
        super().__init__()
        if bgr_to_rgb and rgb_to_bgr:
            raise ValueError('Only one channel conversion may be enabled')
        if (mean is None) != (std is None):
            raise ValueError('mean and std must be supplied together')
        self.mean = mean
        self.std = std
        # Underscore-prefixed Vars stay out of Jittor state_dict / parameters.
        self._mean = (
            jt.array(np.asarray(mean, np.float32)).reshape(1, -1, 1, 1).stop_grad()
            if mean is not None else None
        )
        self._std = (
            jt.array(np.asarray(std, np.float32)).reshape(1, -1, 1, 1).stop_grad()
            if std is not None else None
        )
        self.reverse = bool(bgr_to_rgb or rgb_to_bgr)
        self.divisor = max(1, int(pad_size_divisor))
        self.pad_value = float(pad_value)
        self.use_det_processor = use_det_processor
        self.det_processor = DetDataPreprocessor(
            mean=mean, std=std, bgr_to_rgb=bgr_to_rgb, rgb_to_bgr=rgb_to_bgr,
            pad_size_divisor=pad_size_divisor, pad_value=pad_value,
            batch_augments=batch_augments, **kwargs) if use_det_processor else None

    def execute(self, data, training=False):
        if training:
            if self.use_det_processor:
                return self.det_processor(data, training=True)
            raise NotImplementedError(
                'MOT detector training requires use_det_processor=True and PackDetInputs')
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
            if self._mean is not None:
                im = (im - self._mean) / self._std
            pad_right = w - im.shape[-1]
            pad_bottom = h - im.shape[-2]
            if pad_right > 0 or pad_bottom > 0:
                im = nn.pad(im, (0, pad_right, 0, pad_bottom), value=self.pad_value)
            outputs.append(im)
            for frame in sample.video_data_samples:
                frame.set_metainfo(dict(batch_input_shape=(h, w), pad_shape=(h, w)))
        return dict(inputs=jt.stack(outputs), data_samples=samples)
