# Copyright (c) OpenMMLab. All rights reserved.

from .base_sampler import BaseSampler

from utils.builder import build_taskutils

class CombinedSampler(BaseSampler):
    """A sampler that combines positive sampler and negative sampler."""

    def __init__(self, pos_sampler, neg_sampler, **kwargs):
        super(CombinedSampler, self).__init__(**kwargs)
        self.pos_sampler = build_taskutils(pos_sampler, default_args=kwargs)
        self.neg_sampler = build_taskutils(neg_sampler, default_args=kwargs)

    def _sample_pos(self, **kwargs):
        """Sample positive samples."""
        raise NotImplementedError

    def _sample_neg(self, **kwargs):
        """Sample negative samples."""
        raise NotImplementedError
