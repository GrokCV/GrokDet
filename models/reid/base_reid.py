# Copyright (c) OpenMMLab. All rights reserved.
from typing import List, Optional

import torch
import torch.nn as nn
from mmengine.model import BaseModel

from structures import ReIDDataSample
from utils.builder import (build_backbone, build_reid_head,
                           build_reid_neck)


class BaseReID(BaseModel):
    """Local image-classifier composition used by ReID models."""

    def __init__(self, backbone, neck=None, head=None,
                 data_preprocessor=None, init_cfg=None):
        super().__init__(data_preprocessor=data_preprocessor, init_cfg=init_cfg)
        self.backbone = (backbone if isinstance(backbone, nn.Module) else
                         build_backbone(backbone))
        self.neck = (neck if isinstance(neck, nn.Module) else
                     build_reid_neck(neck)) if neck is not None else None
        self.head = (head if isinstance(head, nn.Module) else
                     build_reid_head(head)) if head is not None else None

    @property
    def with_neck(self) -> bool:
        return self.neck is not None

    @property
    def with_head(self) -> bool:
        return self.head is not None

    def extract_feat(self, inputs: torch.Tensor, stage: str = 'neck'):
        if stage not in ('backbone', 'neck'):
            raise ValueError(f'Unsupported ReID feature stage: {stage}')
        feats = self.backbone(inputs)
        if stage == 'backbone':
            return feats
        if self.with_neck:
            feats = self.neck(feats)
        return feats

    def loss(self, inputs, data_samples):
        if not self.with_head:
            raise RuntimeError('ReID loss requires a head.')
        return self.head.loss(self.extract_feat(inputs), data_samples)

    def predict(self, inputs, data_samples=None, **kwargs):
        if not self.with_head:
            raise RuntimeError('ReID prediction requires a head.')
        return self.head.predict(self.extract_feat(inputs), data_samples,
                                 **kwargs)

    def forward(self,
                inputs: torch.Tensor,
                data_samples: Optional[List[ReIDDataSample]] = None,
                mode: str = 'tensor'):
        """The unified entry for a forward process in both training and test.

        The method should accept three modes: "tensor", "predict" and "loss":

        - "tensor": Forward the whole network and return tensor or tuple of
          tensor without any post-processing, same as a common nn.Module.
        - "predict": Forward and return the predictions, which are fully
          processed to a list of :obj:`ReIDDataSample`.
        - "loss": Forward and return a dict of losses according to the given
          inputs and data samples.

        Note that this method doesn't handle neither back propagation nor
        optimizer updating, which are done in the :meth:`train_step`.

        Args:
            inputs (torch.Tensor): The input tensor with shape
                (N, C, H, W) or (N, T, C, H, W).
            data_samples (List[ReIDDataSample], optional): The annotation
                data of every sample. It's required if ``mode="loss"``.
                Defaults to None.
            mode (str): Return what kind of value. Defaults to 'tensor'.

        Returns:
            The return type depends on ``mode``.

            - If ``mode="tensor"``, return a tensor or a tuple of tensor.
            - If ``mode="predict"``, return a list of
              :obj:`ReIDDataSample`.
            - If ``mode="loss"``, return a dict of tensor.
        """
        if inputs.ndim == 5:
            assert inputs.size(0) == 1
            inputs = inputs[0]
        if mode == 'tensor':
            feats = self.extract_feat(inputs)
            return self.head(feats) if self.with_head else feats
        if mode == 'loss':
            if data_samples is None:
                raise ValueError('data_samples are required in loss mode.')
            return self.loss(inputs, data_samples)
        if mode == 'predict':
            return self.predict(inputs, data_samples)
        raise RuntimeError(
            f'Invalid mode "{mode}". Expected tensor, loss or predict.')
