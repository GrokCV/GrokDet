"""Positive/negative box samplers matching ``models/task_modules/samplers``."""

from dataclasses import dataclass
import numpy as np

from ...ops.boxes import sample_indices


@dataclass
class SamplingResult:
    pos_inds: np.ndarray
    neg_inds: np.ndarray
    pos_assigned_gt_inds: np.ndarray


class PseudoSampler:
    """Keep all positive and negative assigned samples without subsampling."""

    def __init__(self, **kwargs) -> None:
        self.cfg = dict(type='PseudoSampler')

    def sample(self, assign_result) -> SamplingResult:
        gt_inds = assign_result.gt_inds if hasattr(assign_result, 'gt_inds') else assign_result
        pos, neg = sample_indices(gt_inds, self.cfg)
        return SamplingResult(pos_inds=pos, neg_inds=neg, pos_assigned_gt_inds=gt_inds[pos] - 1)


class RandomSampler:
    """Randomly sample balanced positive and negative boxes."""

    def __init__(self,
                 num: int,
                 pos_fraction: float,
                 neg_pos_ub: float = -1,
                 add_gt_as_proposals: bool = True,
                 **kwargs) -> None:
        self.add_gt_as_proposals = bool(add_gt_as_proposals)
        self.cfg = dict(
            type='RandomSampler',
            num=int(num),
            pos_fraction=float(pos_fraction),
            neg_pos_ub=neg_pos_ub,
            add_gt_as_proposals=self.add_gt_as_proposals)

    def sample(self, assign_result) -> SamplingResult:
        gt_inds = assign_result.gt_inds if hasattr(assign_result, 'gt_inds') else assign_result
        pos, neg = sample_indices(gt_inds, self.cfg)
        return SamplingResult(pos_inds=pos, neg_inds=neg, pos_assigned_gt_inds=gt_inds[pos] - 1)
