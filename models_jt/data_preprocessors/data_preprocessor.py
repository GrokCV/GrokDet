import numpy as np
import jittor as jt
from jittor import nn


class DetDataPreprocessor(nn.Module):

    def __init__(self, mean, std, pad_size_divisor=1, bgr_to_rgb=False):
        self.mean = np.asarray(mean, np.float32)[:, None, None]
        self.std = np.asarray(std, np.float32)[:, None, None]
        self.divisor = pad_size_divisor
        self.reverse = bgr_to_rgb

    def execute(self, data, training=False):
        images = data['inputs']
        samples = data['data_samples']
        h, w = np.max([im.shape[1:] for im in images], axis=0)
        h, w = ((np.array([h, w]) + self.divisor - 1) // self.divisor *
                self.divisor)
        batch = np.zeros((len(images), 3, h, w), dtype=np.float32)
        for dest, im, sample in zip(batch, images, samples):
            dest[:, :im.shape[1], :im.shape[2]] = (
                (im[::-1] if self.reverse else im) - self.mean) / self.std
            sample.set_metainfo(dict(batch_input_shape=(int(h), int(w))))
        return dict(inputs=jt.array(batch), data_samples=samples)
