# Copyright (c) OpenMMLab. All rights reserved.
"""Base class for multiple object tracking models on the Jittor backend."""

from abc import ABCMeta, abstractmethod
from typing import List, Tuple, Union

from backends.jittor_backend import JtBaseModel


class BaseMOTModel(JtBaseModel, metaclass=ABCMeta):
    """Base class for multiple object tracking matching ``models/mot/base.py``."""

    def __init__(self,
                 data_preprocessor=None,
                 init_cfg=None) -> None:
        super().__init__(data_preprocessor=data_preprocessor, init_cfg=init_cfg)

    def freeze_module(self, module: Union[List[str], Tuple[str], str]) -> None:
        """Freeze submodule(s) during training."""
        if isinstance(module, str):
            modules = [module]
        elif isinstance(module, (list, tuple)):
            modules = list(module)
        else:
            raise TypeError('module must be a str or a list.')
        for name in modules:
            m = getattr(self, name)
            m.eval()
            for param in m.parameters():
                param.stop_grad()

    @property
    def with_detector(self) -> bool:
        return hasattr(self, 'detector') and self.detector is not None

    @property
    def with_reid(self) -> bool:
        return hasattr(self, 'reid') and self.reid is not None

    @property
    def with_motion(self) -> bool:
        return hasattr(self, 'motion') and self.motion is not None

    @property
    def with_track_head(self) -> bool:
        return hasattr(self, 'track_head') and self.track_head is not None

    @property
    def with_tracker(self) -> bool:
        return hasattr(self, 'tracker') and self.tracker is not None

    def forward(self,
                inputs,
                data_samples=None,
                mode: str = 'predict',
                **kwargs):
        if mode == 'loss':
            return self.loss(inputs, data_samples, **kwargs)
        if mode == 'predict':
            return self.predict(inputs, data_samples, **kwargs)
        if mode == 'tensor':
            return self._forward(inputs, data_samples, **kwargs)
        raise RuntimeError(
            f'Invalid mode "{mode}". Only supports loss, predict and tensor mode')

    @abstractmethod
    def loss(self, inputs, data_samples, **kwargs):
        """Calculate losses from a batch of inputs and data samples."""

    @abstractmethod
    def predict(self, inputs, data_samples, **kwargs):
        """Predict results from a video and data samples with post-processing."""

    def _forward(self, inputs, data_samples=None, **kwargs):
        raise NotImplementedError(
            "_forward function (namely 'tensor' mode) is not supported now")
