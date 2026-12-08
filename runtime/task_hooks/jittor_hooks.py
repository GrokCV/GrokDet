"""Native training hooks selected by the explicit Jittor catalog."""
import math

import jittor as jt
import numpy as np
from mmengine.hooks.hook import Hook
from . import __all__ as common_exports


class EMAHook(Hook):
    """YOLOX EMA with deployment weights and raw optimizer weights on resume."""
    priority = 'NORMAL'

    def __init__(self,
                 ema_type='ExponentialMovingAverage',
                 momentum=.0002,
                 gamma=2000,
                 interval=1,
                 update_buffers=False,
                 begin_iter=0,
                 begin_epoch=0,
                 strict_load=False,
                 device=None):
        if ema_type not in ('ExponentialMovingAverage', 'ExpMomentumEMA',
                            'MomentumAnnealingEMA'):
            raise ValueError(f'Unsupported Jittor EMA type: {ema_type}')
        if not 0 < momentum < 1 or interval < 1 or gamma <= 0:
            raise ValueError('Invalid EMA momentum, interval or gamma')
        if begin_epoch and begin_iter:
            raise ValueError('Specify only one of begin_epoch and begin_iter')
        self.ema_type, self.momentum, self.gamma = ema_type, momentum, gamma
        self.interval, self.update_buffers = interval, update_buffers
        self.begin_iter, self.begin_epoch = begin_iter, begin_epoch
        self.strict_load = strict_load
        self.steps, self._swapped = 0, False

    def before_run(self, runner):
        self.src_model = runner.model
        self._ema = {
            k: v.detach().clone().stop_grad()
            for k, v in self.src_model.state_dict().items()
        }

    @jt.no_grad()
    def after_train_iter(self,
                         runner,
                         batch_idx,
                         data_batch=None,
                         outputs=None):
        if self.begin_epoch:
            started = runner.epoch + 1 >= self.begin_epoch
        else:
            started = runner.iter + 1 >= self.begin_iter
        momentum = self.momentum
        if self.ema_type == 'ExpMomentumEMA':
            momentum += (1 - momentum) * math.exp(
                -(1 + self.steps) / self.gamma)
        elif self.ema_type == 'MomentumAnnealingEMA':
            momentum = max(momentum, self.gamma / (self.gamma + self.steps))
        for key, value in self.src_model.state_dict().items():
            buffer = key.endswith(
                ('.running_mean', '.running_var', '.num_batches_tracked'))
            copy_buffer = buffer and not self.update_buffers
            if not started or self.steps == 0 or copy_buffer:
                self._ema[key].assign(value)
            elif self.steps % self.interval == 0:
                if str(value.dtype).startswith(('float', 'bfloat')):
                    self._ema[key].assign(self._ema[key] * (1 - momentum) +
                                          value * momentum)
                else:
                    self._ema[key].assign(value)
        if started:
            self.steps += 1
        jt.sync_all()

    @jt.no_grad()
    def _swap(self):
        for key, value in self.src_model.state_dict().items():
            tmp = value.detach().clone()
            value.assign(self._ema[key])
            self._ema[key] = tmp.stop_grad()
        self._swapped = not self._swapped
        jt.sync_all()

    def before_val_epoch(self, runner):
        self._swap()

    def after_val_epoch(self, runner, metrics=None):
        self._swap()

    before_test_epoch = before_val_epoch
    after_test_epoch = after_val_epoch

    def before_save_checkpoint(self, runner, checkpoint):
        live = self.src_model.state_dict()
        if self._swapped:
            raw, average = self._ema, live
        else:
            raw, average = live, self._ema
        checkpoint['state_dict'] = {
            k: v.numpy().copy()
            for k, v in average.items()
        }
        checkpoint['ema_state_dict'] = {
            'steps': np.array(self.steps, np.int64),
            **{
                'module.' + k: v.numpy().copy()
                for k, v in raw.items()
            }
        }

    @jt.no_grad()
    def after_load_checkpoint(self, runner, checkpoint):
        live = self.src_model.state_dict()
        # Runtime already loaded deployment weights. Capture those for EMA,
        # then restore raw weights associated with the saved optimizer state.
        self._ema = {
            k: v.detach().clone().stop_grad()
            for k, v in live.items()
        }
        if runner._resume and 'ema_state_dict' in checkpoint:
            state = checkpoint['ema_state_dict']
            raw = {
                k[7:]: v
                for k, v in state.items() if k.startswith('module.')
            }
            if self.strict_load and set(raw) != set(live):
                raise RuntimeError(
                    'EMA checkpoint parameters do not match the resumed model')
            for key in live.keys() & raw.keys():
                if tuple(np.shape(raw[key])) != tuple(live[key].shape):
                    raise ValueError(f'EMA checkpoint shape mismatch: {key}')
                live[key].assign(jt.array(raw[key]))
            self.steps = int(np.asarray(state['steps']).item())


class SyncNormHook(Hook):

    def before_val_epoch(self, runner):
        if not jt.in_mpi or jt.world_size == 1:
            return
        for module in runner.model.modules():
            if isinstance(module, jt.nn.BatchNorm):
                for value in module.state_dict().values():
                    value.assign(value.mpi_all_reduce('mean'))
        jt.sync_all()


__all__ = list(common_exports) + ['EMAHook']


def __getattr__(name):
    if name in common_exports:
        from . import __getattr__ as common_getattr
        return common_getattr(name)
    raise AttributeError(name)
