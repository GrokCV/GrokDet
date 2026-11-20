"""MMEngine-compatible parameter schedulers for the Jittor backend."""

import math
from collections import Counter
from mmengine.optim_factors import constant_factor, milestone_factor
from typing import Any, Dict, List, Optional, Sequence

INF = int(1e9)


class _JtParamScheduler:
    """Base learning-rate scheduler compatible with MMEngine ParamSchedulerHook."""

    def __init__(self,
                 optimizer,
                 param_name: str = 'lr',
                 begin: int = 0,
                 end: int = INF,
                 last_step: int = -1,
                 by_epoch: bool = True,
                 verbose: bool = False) -> None:
        self.optimizer = optimizer
        self.param_name = param_name
        self.begin = int(begin)
        self.end = int(end) if end is not None else INF
        self.by_epoch = bool(by_epoch)
        self.verbose = verbose

        self.base_values = [
            float(group.get(param_name, getattr(optimizer, param_name, 0.0)))
            for group in optimizer.param_groups
        ]
        self.last_step = int(last_step)
        self._global_step = -1
        self.step()

    @classmethod
    def build_iter_from_epoch(cls,
                              optimizer,
                              *args,
                              begin: int = 0,
                              end: int = INF,
                              epoch_length: int = 1,
                              **kwargs):
        iter_begin = int(begin) * int(epoch_length)
        iter_end = INF if end is None or end == INF else int(end) * int(epoch_length)
        if 'milestones' in kwargs:
            kwargs = kwargs.copy()
            kwargs['milestones'] = [int(m) * int(epoch_length) for m in kwargs['milestones']]
        if 'T_max' in kwargs and kwargs['T_max'] is not None:
            kwargs = kwargs.copy()
            kwargs['T_max'] = int(kwargs['T_max']) * int(epoch_length)
        return cls(
            optimizer,
            *args,
            begin=iter_begin,
            end=iter_end,
            by_epoch=False,
            **kwargs)

    def _get_value(self) -> List[float]:
        raise NotImplementedError

    def _apply_values(self, values: List[float]) -> None:
        for group, val in zip(self.optimizer.param_groups, values):
            group[self.param_name] = float(val)
        if self.param_name == 'lr' and hasattr(self.optimizer, 'set_lr'):
            self.optimizer.set_lr(values)

    def step(self) -> None:
        self._global_step += 1
        if self.begin <= self._global_step < self.end:
            self.last_step = self._global_step - self.begin
            values = self._get_value()
            self._apply_values(values)

    def state_dict(self) -> Dict[str, Any]:
        return {
            'begin': self.begin,
            'end': self.end,
            'by_epoch': self.by_epoch,
            'last_step': self.last_step,
            '_global_step': self._global_step,
            'base_values': list(self.base_values),
        }

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        self.begin = int(state_dict.get('begin', self.begin))
        self.end = int(state_dict.get('end', self.end))
        self.by_epoch = bool(state_dict.get('by_epoch', self.by_epoch))
        self.last_step = int(state_dict.get('last_step', self.last_step))
        self._global_step = int(state_dict.get('_global_step', self._global_step))
        if 'base_values' in state_dict:
            self.base_values = [float(v) for v in state_dict['base_values']]


class ConstantLR(_JtParamScheduler):
    """Multiply learning rate by a constant factor during [begin, end)."""

    def __init__(self,
                 optimizer,
                 factor: float = 1.0 / 3,
                 begin: int = 0,
                 end: int = INF,
                 last_step: int = -1,
                 by_epoch: bool = True,
                 verbose: bool = False) -> None:
        self.factor = float(factor)
        super().__init__(
            optimizer,
            param_name='lr',
            begin=begin,
            end=end,
            last_step=last_step,
            by_epoch=by_epoch,
            verbose=verbose)

    def _get_value(self) -> List[float]:
        factor = constant_factor(self.last_step, self.end-self.begin-1, self.factor)
        return [group['lr'] * factor for group in self.optimizer.param_groups]


class LinearLR(_JtParamScheduler):
    """Linearly decay/warmup learning rate from start_factor to end_factor."""

    def __init__(self,
                 optimizer,
                 start_factor: float = 1.0 / 3,
                 end_factor: float = 1.0,
                 begin: int = 0,
                 end: int = INF,
                 last_step: int = -1,
                 by_epoch: bool = True,
                 verbose: bool = False) -> None:
        self.start_factor = float(start_factor)
        self.end_factor = float(end_factor)
        self.total_iters = max(1, int(end) - int(begin))
        super().__init__(
            optimizer,
            param_name='lr',
            begin=begin,
            end=end,
            last_step=last_step,
            by_epoch=by_epoch,
            verbose=verbose)

    def _get_value(self) -> List[float]:
        progress = min(1.0, max(0.0, self.last_step / float(self.total_iters)))
        factor = self.start_factor + (self.end_factor - self.start_factor) * progress
        return [base * factor for base in self.base_values]


class MultiStepLR(_JtParamScheduler):
    """Decay learning rate by gamma at each milestone."""

    def __init__(self,
                 optimizer,
                 milestones: Sequence[int],
                 gamma: float = 0.1,
                 begin: int = 0,
                 end: int = INF,
                 last_step: int = -1,
                 by_epoch: bool = True,
                 verbose: bool = False) -> None:
        self.milestones = Counter(int(m) for m in milestones)
        self.gamma = float(gamma)
        super().__init__(
            optimizer,
            param_name='lr',
            begin=begin,
            end=end,
            last_step=last_step,
            by_epoch=by_epoch,
            verbose=verbose)

    def _get_value(self) -> List[float]:
        factor = milestone_factor(self.last_step, self.milestones, self.gamma)
        return [group['lr'] * factor for group in self.optimizer.param_groups]


class CosineAnnealingLR(_JtParamScheduler):
    """Cosine annealing learning rate schedule."""

    def __init__(self,
                 optimizer,
                 T_max: Optional[int] = None,
                 eta_min: float = 0.0,
                 eta_min_ratio: Optional[float] = None,
                 begin: int = 0,
                 end: int = INF,
                 last_step: int = -1,
                 by_epoch: bool = True,
                 verbose: bool = False) -> None:
        self.T_max = int(T_max) if T_max is not None else max(1, int(end) - int(begin))
        self.eta_min = float(eta_min)
        self.eta_min_ratio = eta_min_ratio
        super().__init__(
            optimizer,
            param_name='lr',
            begin=begin,
            end=end,
            last_step=last_step,
            by_epoch=by_epoch,
            verbose=verbose)

    def _get_value(self) -> List[float]:
        step = min(self.last_step, self.T_max)
        cosine = 0.5 * (1.0 + math.cos(math.pi * step / float(max(1, self.T_max))))
        values = []
        for base in self.base_values:
            eta_min = (base * self.eta_min_ratio
                       if self.eta_min_ratio is not None else self.eta_min)
            values.append(eta_min + (base - eta_min) * cosine)
        return values


__all__ = [
    'ConstantLR',
    'LinearLR',
    'MultiStepLR',
    'CosineAnnealingLR',
]
