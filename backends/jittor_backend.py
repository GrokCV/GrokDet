"""Jittor backend implementation for GrokDet.

Provides native Jittor counterparts for the framework primitives required by
GrokDet's lightweight runtime: BaseModel, multiprocess DataLoader backed by
``jittor.dataset.Dataset``, OptimWrapper (with gradient accumulation & native
AMP), native ``jt.save``/``jt.load`` Checkpoint, and MPI distributed helpers.
"""

from contextlib import nullcontext
import os
import pickle
import random
import re
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple, Type, Union

import jittor as jt
import jittor.nn as jnn
from jittor.dataset import Dataset as JtDataset
import numpy as np

from .catalog_tables import JITTOR_CATALOG_MODULES
from .checkpoint import scheduler_state_dict

NAME = 'jittor'
Sequential = jnn.Sequential


class DatasetBase:
    """Lightweight dataset base class when PyTorch is not installed."""


class SamplerBase:
    """Lightweight sampler base class when PyTorch is not installed."""

    def __init__(self, data_source: Optional[Any] = None) -> None:
        self.data_source = data_source

    def __iter__(self):
        raise NotImplementedError


class BatchSamplerBase(SamplerBase):
    """Lightweight batch sampler base class matching torch.utils.data.BatchSampler."""

    def __init__(self, sampler, batch_size: int, drop_last: bool) -> None:
        super().__init__(sampler)
        self.sampler = sampler
        self.batch_size = int(batch_size)
        self.drop_last = bool(drop_last)

    def __iter__(self):
        batch = []
        for idx in self.sampler:
            batch.append(idx)
            if len(batch) == self.batch_size:
                yield batch
                batch = []
        if batch and not self.drop_last:
            yield batch

    def __len__(self) -> int:
        if self.drop_last:
            return len(self.sampler) // self.batch_size
        return (len(self.sampler) + self.batch_size - 1) // self.batch_size


def get_catalog_modules() -> Dict[str, str]:
    return JITTOR_CATALOG_MODULES


def is_tensor(obj: Any) -> bool:
    return isinstance(obj, jt.Var)


def is_module(obj: Any) -> bool:
    return isinstance(obj, jt.Module)


def _array_to_var(arr: np.ndarray) -> jt.Var:
    var = jt.array(arr)
    if arr.dtype == np.int64 and str(var.dtype) != 'int64':
        var = var.int64()
    return var


def to_tensor(data: Any) -> jt.Var:
    """Convert Python/NumPy data to a native ``jt.Var``."""
    if isinstance(data, jt.Var):
        return data
    if isinstance(data, np.ndarray):
        return _array_to_var(data)
    if isinstance(data, Sequence) and not isinstance(data, str):
        return _array_to_var(np.asarray(data))
    if isinstance(data, int) and not isinstance(data, bool):
        return jt.array(np.asarray([data], dtype=np.int64)).int64()
    if isinstance(data, float):
        return jt.array(np.asarray([data], dtype=np.float32)).float32()
    raise TypeError(f'type {type(data)} cannot be converted to tensor.')


def to_pipeline_tensor(data: Any) -> np.ndarray:
    """Keep data pipeline outputs as contiguous NumPy arrays for Jittor.

    DataPreprocessor converts collated batches into ``jt.Var`` on the main
    process, avoiding cross-process Jittor Var serialization issues.
    """
    if isinstance(data, jt.Var):
        return data.numpy()
    if isinstance(data, np.ndarray):
        return data
    if isinstance(data, Sequence) and not isinstance(data, str):
        return np.asarray(data)
    if isinstance(data, int):
        return np.asarray([data], dtype=np.int64)
    if isinstance(data, float):
        return np.asarray([data], dtype=np.float32)
    raise TypeError(f'type {type(data)} cannot be converted to array.')


def to_numpy(data: Any) -> np.ndarray:
    if isinstance(data, jt.Var):
        return data.numpy()
    if isinstance(data, np.ndarray):
        return data
    return np.asarray(data)


def to_cpu(data: Any) -> Any:
    if isinstance(data, jt.Var):
        return data.numpy()
    if hasattr(data, 'numpy'):
        return data.numpy()
    return data


def resolve_basic_layer_class(layer_type: str) -> Optional[Type]:
    if not isinstance(layer_type, str) or not layer_type:
        return None
    import models_jt.layers as jt_layers

    if hasattr(jt_layers, layer_type):
        layer_cls = getattr(jt_layers, layer_type)
        if isinstance(layer_cls, type) and issubclass(layer_cls, jnn.Module):
            return layer_cls

    if hasattr(jnn, layer_type):
        layer_cls = getattr(jnn, layer_type)
        if isinstance(layer_cls, type) and issubclass(layer_cls, jnn.Module):
            return layer_cls

    return None


def tensor_to_float(value: Any) -> float:
    if isinstance(value, jt.Var):
        return float(value.item())
    if isinstance(value, np.ndarray):
        return float(value.item())
    return float(value)


def detach_scalar(value: Any) -> Any:
    if isinstance(value, jt.Var):
        return value.detach()
    return float(value)


def batch_tensors_to_floats(values: Sequence[Any]) -> List[float]:
    if not values:
        return []
    results: List[Optional[float]] = [None] * len(values)
    var_indices: List[int] = []
    vars_list: List[jt.Var] = []
    for idx, val in enumerate(values):
        if isinstance(val, jt.Var):
            var_indices.append(idx)
            vars_list.append(val.reshape(1).float32())
        else:
            results[idx] = tensor_to_float(val)
    if vars_list:
        host_vals = jt.concat(vars_list, dim=0).numpy().reshape(-1)
        for idx, fval in zip(var_indices, host_vals):
            results[idx] = float(fval)
    return results  # type: ignore[return-value]


def make_sampler_generator(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def randperm(n: int, seed: Optional[int] = None, *,
             generator: Optional[np.random.Generator] = None) -> List[int]:
    if generator is None or seed is not None:
        generator = np.random.default_rng(seed)
    return generator.permutation(int(n)).tolist()


def no_grad():
    return jt.no_grad()


def inference_mode():
    return jt.no_grad()


def to_device(model: Any, device: str):
    if str(device).startswith('cuda') and jt.has_cuda:
        jt.flags.use_cuda = 1
    else:
        jt.flags.use_cuda = 0
    return model


def resolve_device(requested_device: str, distributed: bool) -> str:
    if str(requested_device).startswith('cuda'):
        if not jt.has_cuda:
            raise RuntimeError(
                f'CUDA device requested ({requested_device}) but Jittor CUDA '
                'is not available.')
        jt.flags.use_cuda = 1
        if distributed:
            return f'cuda:{get_rank()}'
        return requested_device
    jt.flags.use_cuda = 0
    return requested_device


def set_seed(seed: Optional[int], deterministic: bool, logger=None) -> None:
    if seed is None:
        if logger is not None:
            logger.info('No randomness.seed configured; RNG state is left unchanged.')
        return
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    jt.set_global_seed(seed)
    if logger is not None:
        logger.info(f'Random seed set to {seed} (Jittor)')


def set_worker_seed(seed: int) -> None:
    jt.set_global_seed(int(seed))


def setup_runtime_environment(env_cfg: Dict[str, Any], distributed: bool) -> None:
    workspace_ratio = env_cfg.get('cudnn_workspace_ratio')
    if workspace_ratio is not None:
        if not 0 <= workspace_ratio <= 1:
            raise ValueError('env_cfg.cudnn_workspace_ratio must be between 0 and 1')
        if jt.has_cuda:
            jt.cudnn.set_max_workspace_ratio(float(workspace_ratio))
    mp_cfg = env_cfg.get('mp_cfg', {})
    if not isinstance(mp_cfg, dict):
        raise TypeError(f'env_cfg.mp_cfg must be a dict, but got {type(mp_cfg)}')
    opencv_num_threads = int(mp_cfg.get('opencv_num_threads', 0))
    try:
        import cv2
        cv2.setNumThreads(opencv_num_threads)
    except Exception:
        pass


def set_cudnn_benchmark(enabled: bool) -> None:
    return None


def default_pin_memory(device: Optional[str]) -> bool:
    return False


def configure_data_preprocessor(model: Any,
                                non_blocking: Optional[bool] = None) -> None:
    return None


def autocast_context(precision: str, device: str):
    precision = str(precision or 'fp32').lower()
    if precision == 'fp32':
        return nullcontext()
    if precision == 'fp16':
        return jt.flag_scope(amp_level=3)
    raise ValueError(
        f'Unsupported Jittor inference precision "{precision}". '
        'Supported: "fp32", "fp16".')


def optimize_model_for_inference(model: Any,
                                 *,
                                 fuse_conv_bn: bool = False,
                                 channels_last: bool = False,
                                 compile_model: bool = False,
                                 logger=None):
    unsupported = []
    if fuse_conv_bn:
        unsupported.append('--fuse-conv-bn')
    if channels_last:
        unsupported.append('--channels-last')
    if compile_model:
        unsupported.append('--compile')
    if unsupported and logger is not None:
        logger.warning(
            f'Ignoring PyTorch-only inference options on Jittor backend: '
            f'{", ".join(unsupported)}')
    return model


def default_collate(batch: List[Dict]) -> Dict:
    """Collate list of sample dicts into lists per key (padded in preprocessor)."""
    elem = batch[0]
    return {key: [d[key] for d in batch] for key in elem}


class _JtBatchDataset(JtDataset):
    """Native ``jittor.dataset.Dataset`` running per-batch fetch + collate in workers."""

    def __init__(self, dataset, batch_indices: List[List[int]], collate_fn,
                 num_workers: int) -> None:
        super().__init__(
            batch_size=1,
            shuffle=False,
            drop_last=False,
            num_workers=num_workers,
            keep_numpy_array=True)
        self._source_dataset = dataset
        self._batch_indices = batch_indices
        self._collate_fn = collate_fn
        self.total_len = len(batch_indices)

    def _get_index_list(self):
        # GrokDet samplers already shard indices across MPI ranks; bypass
        # JtDataset's built-in MPI scatter (which assumes global batch_size >=
        # world_size and would double-shard).
        self.real_len = self.total_len
        self.real_batch_size = self.batch_size
        self.batch_len = self.real_len
        return np.arange(self.real_len, dtype=np.int32)

    def __getitem__(self, batch_idx: int):
        indices = self._batch_indices[batch_idx]
        samples = [self._source_dataset[i] for i in indices]
        return self._collate_fn(samples)

    def collate_batch(self, batch):
        return batch[0]


class JtDataLoader:
    """DataLoader for Jittor supporting GrokDet samplers and native multiprocess workers."""

    def __init__(self,
                 dataset,
                 batch_size: int = 1,
                 shuffle: bool = False,
                 sampler=None,
                 batch_sampler=None,
                 drop_last: bool = False,
                 collate_fn=None,
                 num_workers: int = 0,
                 **kwargs) -> None:
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.sampler = sampler
        self.batch_sampler = batch_sampler
        self.drop_last = bool(drop_last)
        self.collate_fn = collate_fn or default_collate
        self.num_workers = max(0, int(num_workers))

    def _iter_batches(self):
        if self.batch_sampler is not None:
            for indices in self.batch_sampler:
                yield list(indices)
            return

        if self.sampler is not None:
            indices = iter(self.sampler)
        else:
            indices = list(range(len(self.dataset)))
            if self.shuffle:
                random.shuffle(indices)

        batch = []
        for idx in indices:
            batch.append(idx)
            if len(batch) == self.batch_size:
                yield batch
                batch = []
        if batch and not self.drop_last:
            yield batch

    def _is_infinite(self) -> bool:
        sampler = self.batch_sampler.sampler if self.batch_sampler is not None else self.sampler
        return getattr(sampler, 'is_infinite', False)

    def __iter__(self):
        if self.num_workers <= 0:
            for batch_indices in self._iter_batches():
                samples = [self.dataset[i] for i in batch_indices]
                yield self.collate_fn(samples)
            return

        if not self._is_infinite():
            all_batches = list(self._iter_batches())
            if not all_batches:
                return
            workers = min(self.num_workers, len(all_batches))
            loader = _JtBatchDataset(
                self.dataset, all_batches, self.collate_fn, num_workers=workers)
            yield from loader
            return

        # For infinite samplers, prefetch bounded windows in native Jittor workers.
        chunk_size = max(32, self.num_workers * 16)
        batch_iter = self._iter_batches()
        while True:
            chunk = []
            for _ in range(chunk_size):
                try:
                    chunk.append(next(batch_iter))
                except StopIteration:
                    break
            if not chunk:
                return
            workers = min(self.num_workers, len(chunk))
            loader = _JtBatchDataset(
                self.dataset, chunk, self.collate_fn, num_workers=workers)
            yield from loader

    def __len__(self) -> int:
        if self.batch_sampler is not None:
            return len(self.batch_sampler)
        total = len(self.sampler) if self.sampler is not None else len(self.dataset)
        if self.drop_last:
            return total // self.batch_size
        return (total + self.batch_size - 1) // self.batch_size


def build_dataloader(dataset,
                     batch_size,
                     num_workers,
                     shuffle=True,
                     sampler=None,
                     batch_sampler=None,
                     collate_fn=None,
                     drop_last=False,
                     **kwargs):
    return JtDataLoader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
        batch_sampler=batch_sampler,
        drop_last=drop_last,
        collate_fn=collate_fn or default_collate,
        num_workers=num_workers,
        **kwargs)


class JtBaseModel(jt.Module):
    """BaseModel for Jittor implementing the GrokDet BaseModel contract.

    Subclasses implement ``forward(inputs, data_samples, mode=...)``.
    ``execute`` delegates to ``forward`` so ``model(...)`` works identically
    to PyTorch models while staying idiomatic in Jittor.
    """

    def __init__(self,
                 data_preprocessor: Optional[Union[dict, jt.Module]] = None,
                 init_cfg: Optional[dict] = None) -> None:
        super().__init__()
        self.init_cfg = init_cfg
        self._is_init = False

        if data_preprocessor is None:
            data_preprocessor = dict(type='BaseDataPreprocessor')
        if isinstance(data_preprocessor, jt.Module):
            self.data_preprocessor = data_preprocessor
        elif isinstance(data_preprocessor, dict):
            self.data_preprocessor = self._build_data_preprocessor(
                data_preprocessor)
        else:
            raise TypeError(
                'data_preprocessor should be a dict or jt.Module, '
                f'but got {type(data_preprocessor)}')

    @staticmethod
    def _build_data_preprocessor(cfg: dict) -> jt.Module:
        from utils.explicit_catalogs import get_explicit_catalog

        cfg_ = cfg.copy()
        preprocess_type = cfg_.pop('type', 'BaseDataPreprocessor')
        catalog = get_explicit_catalog('models.data_preprocessors')
        if preprocess_type not in catalog:
            raise KeyError(
                f'Unsupported Jittor data_preprocessor type: {preprocess_type}. '
                f'Supported: {sorted(catalog.keys())}')
        return catalog[preprocess_type](**cfg_)

    def execute(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def train(self):
        super().train()
        # Jittor changes submodules' is_train flags without calling their train().
        for module in self.modules():
            if hasattr(module, 'freeze'):
                module.freeze()
        return self

    def forward(self, inputs, data_samples=None, mode: str = 'tensor'):
        raise NotImplementedError

    def init_weights(self) -> None:
        if self._is_init:
            return
        configs = self.init_cfg if isinstance(self.init_cfg, list) else [self.init_cfg]
        pretrained = [cfg for cfg in configs if cfg and cfg.get('type') == 'Pretrained']
        if pretrained:
            # A model checkpoint takes precedence over backbone initialization.
            # Initialize trainable heads (e.g. changed class counts), but do
            # not download a second pretrained backbone underneath it.
            def initialize_local(module):
                child_cfg = getattr(module, 'init_cfg', None)
                child_cfgs = child_cfg if isinstance(child_cfg, list) else [child_cfg]
                if any(cfg and cfg.get('type') == 'Pretrained' for cfg in child_cfgs):
                    return
                if isinstance(module, JtBaseModel):
                    for child in module.children():
                        initialize_local(child)
                elif hasattr(module, 'init_weights'):
                    module.init_weights()
            for module in self.children():
                initialize_local(module)
            for cfg in pretrained:
                self.load_report = {}
                load_checkpoint(self, cfg['checkpoint'],
                                strict=cfg.get('strict', False),
                                prefix=cfg.get('prefix'), report=self.load_report)
            self._is_init = True
            return
        for module in self.children():
            if hasattr(module, 'init_weights'):
                module.init_weights()
        self._is_init = True

    def _run_forward(self, data: Union[dict, tuple, list], mode: str):
        if isinstance(data, dict):
            return self(**data, mode=mode)
        if isinstance(data, (list, tuple)):
            return self(*data, mode=mode)
        raise TypeError(
            f'Output of data_preprocessor must be dict/list/tuple, got {type(data)}')

    def _parse_losses_vars(self, losses: Dict[str, Any]) -> Tuple[jt.Var, Dict[str, jt.Var]]:
        reduced = {}
        for name, value in losses.items():
            if isinstance(value, jt.Var):
                reduced[name] = value.mean()
            elif isinstance(value, (tuple, list)):
                reduced[name] = sum(term.mean() for term in value)
            else:
                raise TypeError(f'Unsupported loss value for {name}: {type(value)}')
        terms = [value for name, value in reduced.items() if 'loss' in name]
        if not terms:
            raise ValueError('No loss terms found in model loss output.')
        total = sum(terms)
        reduced['loss'] = total
        return total, reduced

    def parse_losses(self, losses: Dict[str, Any]) -> Tuple[jt.Var, Dict[str, float]]:
        total, reduced = self._parse_losses_vars(losses)
        values = jt.stack(list(reduced.values())).numpy().reshape(-1)
        return total, dict(zip(reduced, map(float, values)))

    def train_step(self, data: Union[dict, tuple, list], optim_wrapper) -> Dict[str, float]:
        data = self.data_preprocessor(data, training=True)
        losses = self._run_forward(data, mode='loss')
        parsed_losses, reduced_vars = self._parse_losses_vars(losses)
        # Keep loss reduction in the lazy graph until backward + optimizer step
        # complete, avoiding a premature forward-only sync before backward.
        optim_wrapper.update_params(parsed_losses)
        values = jt.stack(list(reduced_vars.values())).numpy().reshape(-1)
        return dict(zip(reduced_vars, map(float, values)))

    def val_step(self, data: Union[dict, tuple, list]):
        data = self.data_preprocessor(data, training=False)
        return self._run_forward(data, mode='predict')

    def test_step(self, data: Union[dict, tuple, list]):
        data = self.data_preprocessor(data, training=False)
        return self._run_forward(data, mode='predict')


class JtOptimWrapper:
    """MMEngine-compatible OptimWrapper backed by Jittor optimizers."""

    def __init__(self,
                 optimizer,
                 clip_grad: Optional[Dict[str, Any]] = None,
                 accumulative_counts: int = 1,
                 amp_level: int = 0) -> None:
        self.optimizer = optimizer
        self.clip_grad = clip_grad
        self.accumulative_counts = max(1, int(accumulative_counts))
        self.amp_level = int(amp_level)
        self._inner_count = 0
        self._max_counts = -1
        self._accum_step = 0

    @property
    def param_groups(self):
        return self.optimizer.param_groups

    def initialize_count_status(self, model, init_counts: int, max_counts: int) -> None:
        self._inner_count = int(init_counts)
        self._max_counts = int(max_counts)
        self._accum_step = 0

    def set_lr(self, lrs: List[float]) -> None:
        if lrs:
            self.optimizer.lr = float(lrs[0])
        for group, lr in zip(self.optimizer.param_groups, lrs):
            group['lr'] = float(lr)

    def get_lr(self) -> Dict[str, List[float]]:
        lrs = [
            float(group.get('lr', self.optimizer.lr))
            for group in self.optimizer.param_groups
        ]
        return {'lr': lrs}

    def _clip_gradients(self) -> None:
        if self.clip_grad is None:
            return
        max_norm = float(self.clip_grad.get('max_norm', 35.0))
        norm_type = float(self.clip_grad.get('norm_type', 2.0))
        if self.clip_grad.get('per_tensor', False) and norm_type == 2.:
            # Reduce each gradient to one scalar, then scale every group
            # with the same global L2 coefficient. Native clip_grad_norm
            # materializes a concatenation as large as the entire model.
            grads = [
                g for group in self.optimizer.param_groups
                for p, g in zip(group['params'], group['grads'])
                if not p.is_stop_grad()
            ]
            if grads:
                squared_norms = jt.stack([(g * g).sum() for g in grads])
                total_norm = squared_norms.sum().sqrt()
                coefficient = jt.minimum(max_norm / (total_norm + 1e-6), 1.)
                for grad in grads:
                    grad.update(grad * coefficient)
        else:
            self.optimizer.clip_grad_norm(max_norm, norm_type)

    def update_params(self, loss: jt.Var) -> None:
        self._inner_count += 1
        if self.accumulative_counts == 1:
            if self.clip_grad is not None:
                self.optimizer.zero_grad()
                self.optimizer.backward(loss)
                self._clip_gradients()
                self.optimizer.step()
            else:
                self.optimizer.step(loss)
            return

        if self._accum_step == 0:
            self.optimizer.zero_grad()
        self.optimizer.backward(loss / float(self.accumulative_counts))
        self._accum_step += 1
        should_step = (
            self._accum_step >= self.accumulative_counts
            or (self._max_counts > 0 and self._inner_count >= self._max_counts)
        )
        if should_step:
            self._clip_gradients()
            self.optimizer.step()
            self._accum_step = 0

    def state_dict(self) -> Dict[str, Any]:
        opt_state = self.optimizer.state_dict()
        defaults = opt_state['defaults'].copy()
        defaults['param_groups'] = [
            {k: v for k, v in group.items() if k not in ('params', 'grads')}
            for group in defaults['param_groups']
        ]
        opt_state = dict(defaults=defaults)
        return {
            'optimizer': _vars_to_numpy(opt_state),
            'lr': [float(g.get('lr', self.optimizer.lr)) for g in self.optimizer.param_groups],
        }

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        if 'optimizer' in state_dict and state_dict['optimizer'] is not None:
            self.optimizer.load_state_dict(state_dict['optimizer'])
        if 'lr' in state_dict and state_dict['lr']:
            self.set_lr(state_dict['lr'])


def _build_param_groups(model: jt.Module,
                        base_lr: float,
                        base_wd: float,
                        paramwise_cfg: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    if not paramwise_cfg:
        params = [p for p in model.parameters() if p.requires_grad]
        return [{'params': params, 'lr': base_lr, 'weight_decay': base_wd}]

    bias_lr_mult = float(paramwise_cfg.get('bias_lr_mult', 1.0))
    bias_decay_mult = float(paramwise_cfg.get('bias_decay_mult', 1.0))
    norm_decay_mult = float(paramwise_cfg.get('norm_decay_mult', 1.0))
    custom = paramwise_cfg.get('custom_keys', {})
    # MMEngine resolves overlapping keys by length, with lexical order breaking ties.
    custom_keys = sorted(custom, key=lambda key: (-len(key), key))

    norm_params = {
        id(p) for module in model.modules()
        if isinstance(module, (jnn.BatchNorm, jnn.GroupNorm, jnn.LayerNorm))
        for p in module.parameters()
    }
    groups_map: Dict[Tuple[float, float], List[jt.Var]] = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        lr_mult = 1.0
        wd_mult = 1.0
        match = next((key for key in custom_keys if key in name), None)
        if match is not None:
            lr_mult = float(custom[match].get('lr_mult', 1.0))
            wd_mult = float(custom[match].get('decay_mult', 1.0))
        elif id(param) in norm_params:
            wd_mult = norm_decay_mult
        elif name.endswith('.bias') or name == 'bias':
            lr_mult = bias_lr_mult
            wd_mult = bias_decay_mult
        key = (base_lr * lr_mult, base_wd * wd_mult)
        groups_map.setdefault(key, []).append(param)

    return [
        {'params': params, 'lr': lr, 'weight_decay': wd}
        for (lr, wd), params in groups_map.items()
    ]


def build_optim_wrapper(model: jt.Module,
                        optim_wrapper_cfg: Dict[str, Any],
                        logger=None) -> JtOptimWrapper:
    cfg = optim_wrapper_cfg.copy()
    wrapper_type = cfg.pop('type', 'OptimWrapper')
    if wrapper_type not in ('OptimWrapper', 'AmpOptimWrapper'):
        raise NotImplementedError(
            f'Unsupported Jittor optim_wrapper type {wrapper_type!r}. '
            'Supported: OptimWrapper, AmpOptimWrapper.')

    amp_level = 0
    if wrapper_type == 'AmpOptimWrapper':
        dtype = cfg.pop('dtype', None)
        if str(dtype).lower() in ('bf16', 'bfloat16'):
            raise ValueError('Jittor AMP training does not support BF16. '
                             'Use --amp for native Jittor AMP.')
        amp_level = int(cfg.pop('amp_level', 3))
        jt.flags.amp_level = amp_level
        cfg.pop('loss_scale', None)

    optimizer_cfg = cfg.pop('optimizer', None)
    if not isinstance(optimizer_cfg, dict):
        raise ValueError('optim_wrapper.optimizer must be a dict.')
    optimizer_cfg = optimizer_cfg.copy()
    opt_type = optimizer_cfg.pop('type', 'SGD')
    base_lr = float(optimizer_cfg.pop('lr', 0.01))
    base_wd = float(optimizer_cfg.pop('weight_decay', 0.0))

    paramwise_cfg = cfg.pop('paramwise_cfg', None)
    clip_grad = cfg.pop('clip_grad', None)
    accumulative_counts = int(cfg.pop('accumulative_counts', 1))

    param_groups = _build_param_groups(model, base_lr, base_wd, paramwise_cfg)

    opt_map = {
        'SGD': jt.optim.SGD,
        'Adam': jt.optim.Adam,
        'AdamW': jt.optim.AdamW,
    }
    if opt_type not in opt_map:
        raise ValueError(
            f'Unsupported Jittor optimizer type "{opt_type}". '
            f'Supported: {sorted(opt_map.keys())}')

    optimizer = opt_map[opt_type](
        param_groups, lr=base_lr, weight_decay=base_wd, **optimizer_cfg)
    wrapper = JtOptimWrapper(
        optimizer=optimizer,
        clip_grad=clip_grad,
        accumulative_counts=accumulative_counts,
        amp_level=amp_level)
    if logger is not None:
        amp_note = f', amp_level={amp_level}' if amp_level else ''
        acc_note = f', accum={accumulative_counts}' if accumulative_counts > 1 else ''
        logger.info(f'Using JtOptimWrapper({opt_type}{amp_note}{acc_note}) for training')
    return wrapper


def _vars_to_numpy(obj: Any) -> Any:
    if isinstance(obj, jt.Var):
        return obj.numpy()
    if isinstance(obj, dict):
        return {k: _vars_to_numpy(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_vars_to_numpy(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_vars_to_numpy(v) for v in obj)
    return obj


def _normalize_legacy_key(key: str, expected_keys: set) -> str:
    """Adapt legacy Jittor checkpoint keys to the aligned PyTorch key layout."""
    if key in expected_keys:
        return key
    candidate = key
    if candidate.startswith('backbone.net.'):
        candidate = 'backbone.' + candidate[len('backbone.net.'):]
    candidate = re.sub(
        r'^(neck\.(?:fpn|lateral)_convs\.\d+)\.(weight|bias)$',
        r'\1.conv.\2',
        candidate)
    if candidate in expected_keys:
        return candidate
    return key


def save_checkpoint(model: jt.Module,
                    optim_wrapper,
                    param_schedulers,
                    message_hub,
                    epoch: int,
                    iter_num: int,
                    meta: Dict[str, Any],
                    file_path: str,
                    save_optimizer: bool = True,
                    save_param_scheduler: bool = True,
                    file_client_args=None,
                    backend_args=None,
                    before_save_callback=None) -> None:
    optimizer_state = (
        optim_wrapper.state_dict()
        if save_optimizer and optim_wrapper is not None else None
    )
    checkpoint = {
        'state_dict': model.state_dict(),
        'optim_wrapper': optimizer_state,
        'optimizer': optimizer_state,
        'epoch': epoch,
        'iter': iter_num,
        'scheduler':
        scheduler_state_dict(param_schedulers) if save_param_scheduler else None,
        'meta': meta,
        'message_hub': message_hub.state_dict(),
        'data_rng_state': {'python': random.getstate(), 'numpy': np.random.get_state()},
    }
    if before_save_callback is not None:
        before_save_callback(checkpoint)

    directory = os.path.dirname(os.path.abspath(file_path))
    os.makedirs(directory, exist_ok=True)
    # Save via native jt.save to a temporary .pkl file (so jt.save never invokes
    # torch when file_path ends with .pth), then atomically replace.
    fd, temp_name = tempfile.mkstemp(dir=directory, suffix='.pkl')
    os.close(fd)
    try:
        jt.save(checkpoint, temp_name)
        os.replace(temp_name, file_path)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)


def read_checkpoint(filename: str) -> Dict[str, Any]:
    """Read native, ZIP PyTorch and legacy PyTorch checkpoints without torch."""
    from .torch_checkpoint import load_torch_checkpoint
    filename = str(filename)
    if filename.startswith(('http://', 'https://')):
        from urllib.parse import urlparse
        from jittor_utils.misc import download_url_to_local
        basename = os.path.basename(urlparse(filename).path)
        download_url_to_local(filename, basename, jt.compiler.ck_path, None)
        filename = os.path.join(jt.compiler.ck_path, basename)
    if not os.path.isfile(filename):
        raise FileNotFoundError(f'Checkpoint file not found: {filename}')
    with open(filename, 'rb') as handle:
        magic = handle.read(4)
        handle.seek(0)
        if magic == b'PK\x03\x04':
            return load_torch_checkpoint(filename, zip_format=True)
        payload = pickle.load(handle)
    if isinstance(payload, int) and payload == 0x1950a86a20f9469cfc6c:
        # torch.save(_use_new_zipfile_serialization=False) starts with this
        # magic integer, followed by metadata and tensor storages.
        return load_torch_checkpoint(filename)
    return payload


def load_checkpoint(model: jt.Module,
                    filename: str,
                    map_location: str = 'cpu',
                    strict: bool = False,
                    logger=None,
                    prefix=None,
                    report=None) -> Dict[str, Any]:
    checkpoint = read_checkpoint(filename)

    if isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
        raw_state = checkpoint['state_dict']
    elif isinstance(checkpoint, dict):
        raw_state = checkpoint
        checkpoint = {'state_dict': raw_state}
    else:
        raise TypeError(f'Unsupported checkpoint format in {filename}: {type(checkpoint)}')

    model_state = model.state_dict()
    model_keys = set(model_state)
    if prefix:
        prefix = prefix.rstrip('.') + '.'
        raw_state = {k[len(prefix):]: v for k, v in raw_state.items()
                     if k.startswith(prefix)}
    state_dict = {
        _normalize_legacy_key(k, model_keys): v
        for k, v in raw_state.items()
    }
    ckpt_keys = set(state_dict.keys())
    missing = sorted(model_keys - ckpt_keys)
    # Official MMTracking ByteTrack checkpoints contain legacy EMA buffers.
    # Ignore only buffers with a matching live model parameter and shape.
    ema_keys = {'ema_' + k.replace('.', '_'): k for k in model_keys}
    ignored_ema = {k for k in ckpt_keys if k in ema_keys
                   and tuple(state_dict[k].shape) == tuple(model_state[ema_keys[k]].shape)}
    ema_counters = {'ema_' + k.removesuffix('running_mean').replace('.', '_') + 'num_batches_tracked'
                    for k in model_keys if k.endswith('.running_mean')}
    ignored_ema.update(k for k in ckpt_keys & ema_counters
                       if np.size(to_numpy(state_dict[k])) == 1)
    unexpected = sorted(
        k for k in (ckpt_keys - model_keys)
        if k != 'num_batches_tracked' and not k.endswith('.num_batches_tracked')
        and k not in ignored_ema
    )

    if strict and (missing or unexpected):
        raise RuntimeError(
            f'Strict checkpoint loading failed for {filename}. '
            f'Missing keys ({len(missing)}): {missing[:10]}; '
            f'Unexpected keys ({len(unexpected)}): {unexpected[:10]}')

    if logger is not None:
        if missing:
            logger.warning(f'Missing keys when loading {filename}: {missing[:10]}')
        if unexpected:
            logger.warning(f'Unexpected keys when loading {filename}: {unexpected[:10]}')

    filtered, incompatible = {}, []
    for name in model_keys.intersection(ckpt_keys):
        value = to_numpy(state_dict[name])
        expected_shape = tuple(model_state[name].shape)
        if value.ndim == 0 and expected_shape == (1,):
            value = np.atleast_1d(value)
        if tuple(value.shape) == expected_shape:
            filtered[name] = value
            continue
        message = f'Checkpoint shape for {name}: {value.shape}, expected {expected_shape}'
        incompatible.append(name)
        if strict:
            raise ValueError(message)
        if logger is not None:
            logger.warning(message)
    if not filtered:
        raise RuntimeError(f'No compatible model parameters found in {filename}')
    if logger is None and (missing or unexpected or incompatible):
        import warnings
        warnings.warn(f'Partial checkpoint load from {filename}: '
                      f'{len(missing)} missing, {len(unexpected)} unexpected, '
                      f'{len(incompatible)} incompatible parameters.', stacklevel=2)
    model.load_parameters(filtered)
    if report is not None:
        report.update(checkpoint=str(filename), loaded=len(filtered), missing=missing,
                      unexpected=unexpected, incompatible=incompatible,
                      ignored_ema=sorted(ignored_ema))
    return checkpoint


def init_distributed(env_cfg: Dict[str, Any], launcher: str) -> bool:
    if jt.in_mpi:
        if jt.has_cuda:
            jt.flags.use_cuda = 1
        return True
    if launcher != 'none':
        raise RuntimeError(
            'Jittor distributed training uses MPI. Launch with '
            '`mpirun -np <N> python train.py ...` instead of a PyTorch launcher.')
    return False


def get_dist_info() -> Tuple[int, int]:
    if jt.in_mpi:
        return int(jt.rank), int(jt.world_size)
    return 0, 1


def get_rank() -> int:
    return get_dist_info()[0]


def get_world_size() -> int:
    return get_dist_info()[1]


def is_main_process() -> bool:
    return get_rank() == 0


def barrier(distributed: bool = True) -> None:
    if distributed and jt.in_mpi:
        jt.sync_all(True)


def _mpi_broadcast_object(obj: Any, src: int = 0) -> Any:
    if not jt.in_mpi or jt.world_size <= 1:
        return obj
    if jt.rank == src:
        payload = np.frombuffer(pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL), dtype=np.uint8)
        size_var = jt.array([len(payload)], dtype='int64')
    else:
        payload = None
        size_var = jt.zeros((1,), dtype='int64')
    size = int(size_var.mpi_broadcast(src).item())
    if jt.rank == src:
        buf_var = jt.array(payload)
    else:
        buf_var = jt.zeros((size,), dtype='uint8')
    received = buf_var.mpi_broadcast(src).numpy().tobytes()
    return pickle.loads(received)


def sync_string_from_rank0(value: str, distributed: bool) -> str:
    if not distributed or not jt.in_mpi:
        return value
    return _mpi_broadcast_object(value if get_rank() == 0 else None, src=0)


def broadcast_object_list(data: List[Any], src: int = 0) -> None:
    if not jt.in_mpi or jt.world_size <= 1:
        return None
    broadcasted = _mpi_broadcast_object(list(data) if get_rank() == src else None, src=src)
    data[:] = broadcasted
    return None


def collect_results(results: list, size: int, device: str = 'cpu', tmpdir=None):
    if not jt.in_mpi or jt.world_size <= 1:
        return results[:size]
    rank, world_size = get_dist_info()
    gathered = []
    for src in range(world_size):
        part = _mpi_broadcast_object(results if rank == src else None, src=src)
        gathered.append(part)
    if rank != 0:
        return None
    # Interleave rank shards back to dataset order matching DistributedSampler.
    ordered = []
    max_len = max(len(part) for part in gathered)
    for i in range(max_len):
        for part in gathered:
            if i < len(part):
                ordered.append(part[i])
    return ordered[:size]


def wrap_model_for_distributed_training(model: jt.Module, cfg):
    # Jittor synchronizes gradients automatically under MPI; broadcast initial
    # weights from rank 0 so every rank starts identically.
    if jt.in_mpi:
        model.mpi_param_broadcast(0)
    return model


def destroy_process_group() -> None:
    if jt.in_mpi:
        jt.sync_all(True)
    return None


def should_skip_init_weights(resume_from: Optional[str],
                             load_from: Optional[str],
                             load_strict: bool) -> bool:
    return resume_from is not None or (load_from is not None and load_strict)


def resume_train_iterator(train_iterator, skip_batches: int) -> None:
    # Resume at the next batch within the current pseudo epoch.
    for _ in range(skip_batches):
        next(train_iterator)


def register_hook_helpers() -> None:
    # PyTorch SWA/EMA helpers are not needed on Jittor.
    return None
