"""Training entry for the lightweight runtime.

Usage:
    Single GPU:
        python train.py <config.py> --device cuda:0

    Multi GPU on one node:
        torchrun --nproc_per_node=4 train.py <config.py> --launcher pytorch

Notes:
    - Distributed training requires CUDA. The actual device is always
      resolved from `LOCAL_RANK`.
    - `train_dataloader.sampler` should be a distributed-aware sampler
      such as `DefaultSampler`.
    - Logging is handled by `MMLogger`. Rank 0 writes `work_dir/train.log`
      and non-zero ranks only emit `ERROR` logs to stdout by default.
"""

import argparse
import logging
import os
import sys
from datetime import datetime
from math import ceil
from types import SimpleNamespace
from typing import Any, Dict, Iterator, List, Optional

import torch

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import mmengine.hooks  # noqa: F401
from mmengine.config import Config
from mmengine.dist import init_dist
from mmengine.evaluator import BaseMetric, Evaluator
from mmengine.logging import MMLogger, MessageHub
from mmengine.model import (ExponentialMovingAverage, MomentumAnnealingEMA,
                            MMDistributedDataParallel,
                            StochasticWeightAverage)
from mmengine.optim import build_optim_wrapper
from mmengine.registry import HOOKS, MODELS, VISUALIZERS
from mmengine.runner import load_checkpoint as load_model_checkpoint
from mmengine.runner.checkpoint import (get_state_dict,
                                        save_checkpoint as save_mmengine_checkpoint)
from utils.explicit_catalogs import get_explicit_catalog
from utils.builder import (build_batch_sampler, build_dataloader,
                           build_dataset, build_detector, build_evaluator,
                           build_sampler)

INF = int(1e9)
HOOK_PRIORITY_MAP = {
    'HIGHEST': 0,
    'VERY_HIGH': 10,
    'HIGH': 30,
    'ABOVE_NORMAL': 40,
    'NORMAL': 50,
    'BELOW_NORMAL': 60,
    'LOW': 70,
    'VERY_LOW': 90,
    'LOWEST': 100,
}
SKIPPED_HOOK_TYPES = {
    'ProfilerHook':
    'profiler hooks are not wired into the simplified runtime yet.',
    'NPUProfilerHook':
    'profiler hooks are not wired into the simplified runtime yet.',
    'PrepareTTAHook':
    'test-time augmentation hooks are not used by the training runtime.',
    'EarlyStoppingHook':
    'early stopping is not wired into the simplified runtime yet.',
}


def _to_plain_dict(obj: Any) -> Any:
    """Recursively convert Config/ConfigDict/list into plain Python objects."""
    if isinstance(obj, dict):
        return {k: _to_plain_dict(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_plain_dict(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_to_plain_dict(v) for v in obj)
    return obj


def _register_mmengine_model_helpers() -> None:
    for cls in (StochasticWeightAverage, ExponentialMovingAverage,
                MomentumAnnealingEMA):
        if MODELS.get(cls.__name__) is None:
            MODELS.register_module(module=cls)


def _sort_hooks_by_priority(hooks: List[Any]) -> List[Any]:
    def _priority_value(hook: Any) -> int:
        priority = getattr(hook, 'priority', 'NORMAL')
        if isinstance(priority, str):
            return HOOK_PRIORITY_MAP.get(priority.upper(), HOOK_PRIORITY_MAP['NORMAL'])
        try:
            return int(priority)
        except (TypeError, ValueError):
            return HOOK_PRIORITY_MAP['NORMAL']

    return sorted(hooks, key=_priority_value)


class _SimpleLogProcessor:

    def __init__(self, window_size: int, by_epoch: bool) -> None:
        self.window_size = window_size
        self.by_epoch = by_epoch

    def _history_value(self, history_buffer) -> float:
        window = min(self.window_size, len(history_buffer.data[0]))
        if window <= 0:
            return float(history_buffer.current())
        return float(history_buffer.mean(window))

    def _collect_scalars(self, runner, mode: str) -> Dict[str, float]:
        prefix = f'{mode}/'
        tags = {}
        for key, history_buffer in runner.message_hub.log_scalars.items():
            if not key.startswith(prefix):
                continue
            tag_name = key[len(prefix):]
            tags[tag_name] = self._history_value(history_buffer)

        eta = runner.message_hub.get_info('eta')
        if eta is not None:
            tags['eta'] = float(eta)
        return tags

    @staticmethod
    def _format_eta(seconds: float) -> str:
        seconds = max(0, int(seconds))
        hours = seconds // 3600
        minutes = (seconds % 3600) // 60
        secs = seconds % 60
        return f'{hours:02d}:{minutes:02d}:{secs:02d}'

    def _format_log(self, header: str, tags: Dict[str, float]) -> str:
        ordered_keys = ['lr', 'loss', 'loss_cls', 'loss_bbox', 'time', 'data_time']
        items = []

        for key in ordered_keys:
            if key in tags:
                value = tags.pop(key)
                if key == 'eta':
                    items.append(f'eta: {self._format_eta(value)}')
                else:
                    items.append(f'{key}: {value:.4f}')

        if 'eta' in tags:
            items.append(f'eta: {self._format_eta(tags.pop("eta"))}')

        for key in sorted(tags.keys()):
            value = tags[key]
            items.append(f'{key}: {value:.4f}')

        return f'{header}  ' + '  '.join(items) if items else header

    def get_log_after_iter(self, runner, batch_idx: int, mode: str):
        tags = self._collect_scalars(runner, mode)
        if mode == 'train':
            if self.by_epoch:
                header = (f'Epoch(train) [{runner.epoch + 1}]'
                          f'[{batch_idx + 1}/{len(runner.train_dataloader)}]')
            else:
                header = f'Iter(train) [{runner.iter + 1}/{runner.max_iters}]'
        elif mode == 'val':
            header = f'Val [{batch_idx + 1}/{len(runner.val_dataloader)}]'
        else:
            header = f'Test [{batch_idx + 1}/{len(runner.test_dataloader)}]'
        return tags, self._format_log(header, tags.copy())

    def get_log_after_epoch(self,
                            runner,
                            num_iters: int,
                            mode: str,
                            with_non_scalar: bool = False):
        tags = self._collect_scalars(runner, mode)
        if mode == 'val':
            header = f'Val({mode}) [{num_iters}/{num_iters}]'
        elif mode == 'test':
            header = f'Test({mode}) [{num_iters}/{num_iters}]'
        else:
            header = f'Train({mode}) [{num_iters}/{num_iters}]'
        return tags, self._format_log(header, tags.copy())


class _HookManager:

    def __init__(self, hooks: List[Any]) -> None:
        self.hooks = _sort_hooks_by_priority(hooks)

    def has_hook_type(self, hook_type: str) -> bool:
        return any(type(hook).__name__ == hook_type for hook in self.hooks)

    def get_hook(self, hook_type: str):
        for hook in self.hooks:
            if type(hook).__name__ == hook_type:
                return hook
        raise KeyError(f'Hook {hook_type} is not registered in the runtime')

    def call(self, stage: str, runner, **kwargs) -> None:
        for hook in self.hooks:
            method = getattr(hook, stage, None)
            if method is None:
                continue
            method(runner, **kwargs)


class _LightRunner:

    def __init__(self,
                 model,
                 cfg,
                 work_dir,
                 logger,
                 message_hub,
                 optim_wrapper,
                 param_schedulers,
                 log_processor,
                 visualizer,
                 train_dataloader,
                 val_dataloader,
                 hook_manager,
                 max_epochs,
                 max_iters,
                 timestamp=None):
        self.model = model
        self.cfg = cfg
        self.work_dir = work_dir
        self.logger = logger
        self.message_hub = message_hub
        self.optim_wrapper = optim_wrapper
        self.param_schedulers = param_schedulers
        self.log_processor = log_processor
        self.visualizer = visualizer
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        self.test_dataloader = None
        self.hook_manager = hook_manager
        self.max_epochs = max_epochs
        self.max_iters = max_iters
        self.epoch = 0
        self.iter = 0
        self.seed = cfg.get('randomness', {}).get('seed', None)
        self.timestamp = timestamp or datetime.now().strftime('%Y%m%d_%H%M%S')
        self.experiment_name = os.path.basename(os.path.normpath(work_dir))
        self.log_dir = work_dir
        self._log_dir = work_dir
        self.train_loop = SimpleNamespace(dataloader=train_dataloader)
        self._train_loop = self.train_loop
        self._resume = False

    def save_checkpoint(self,
                        out_dir,
                        filename,
                        file_client_args=None,
                        save_optimizer=True,
                        save_param_scheduler=True,
                        meta=None,
                        by_epoch=True,
                        backend_args=None,
                        **kwargs) -> None:
        os.makedirs(out_dir, exist_ok=True)
        file_path = filename if os.path.isabs(filename) else os.path.join(
            out_dir, filename)
        checkpoint_meta = meta.copy() if meta is not None else {}
        checkpoint = {
            'state_dict':
            get_state_dict(self.model),
            'optim_wrapper':
            self.optim_wrapper.state_dict() if save_optimizer else None,
            'optimizer':
            self.optim_wrapper.optimizer.state_dict() if save_optimizer else None,
            'epoch':
            checkpoint_meta.get('epoch', self.epoch),
            'iter':
            checkpoint_meta.get('iter', self.iter),
            'scheduler':
            _scheduler_state_dict(self.param_schedulers)
            if save_param_scheduler else None,
            'meta':
            checkpoint_meta,
            'message_hub':
            self.message_hub.state_dict()
        }
        self.hook_manager.call(
            'before_save_checkpoint', self, checkpoint=checkpoint)
        save_mmengine_checkpoint(
            checkpoint,
            file_path,
            file_client_args=file_client_args,
            backend_args=backend_args)


def _build_runtime_hooks(cfg, logger):
    _register_mmengine_model_helpers()

    hooks = []
    default_hooks_cfg = _to_plain_dict(cfg.get('default_hooks', {}))
    custom_hooks_cfg = _to_plain_dict(cfg.get('custom_hooks', []))

    if not isinstance(default_hooks_cfg, dict):
        raise TypeError(
            f'default_hooks must be a dict, but got {type(default_hooks_cfg)}')
    if not isinstance(custom_hooks_cfg, list):
        raise TypeError(
            f'custom_hooks must be a list, but got {type(custom_hooks_cfg)}')

    for hook_name, hook_cfg in default_hooks_cfg.items():
        if not isinstance(hook_cfg, dict):
            raise TypeError(
                f'default_hooks.{hook_name} must be a dict, but got '
                f'{type(hook_cfg)}')

        hook_type = str(hook_cfg.get('type', '')).split('.')[-1]
        if not hook_type:
            raise KeyError(f'default_hooks.{hook_name} must define type')

        if hook_type in SKIPPED_HOOK_TYPES:
            logger.info(
                f'Skipping default hook {hook_type}: {SKIPPED_HOOK_TYPES[hook_type]}'
            )
            continue

        hooks.append(HOOKS.build(hook_cfg))

    for hook_cfg in custom_hooks_cfg:
        if not isinstance(hook_cfg, dict):
            raise TypeError(
                f'Each custom hook must be a dict, but got {type(hook_cfg)}')
        hook_type = str(hook_cfg.get('type', '')).split('.')[-1]
        if not hook_type:
            raise KeyError('Each custom hook must define type')
        if hook_type in SKIPPED_HOOK_TYPES:
            logger.info(
                f'Skipping custom hook {hook_type}: {SKIPPED_HOOK_TYPES[hook_type]}'
            )
            continue
        hooks.append(HOOKS.build(hook_cfg))

    return _HookManager(hooks)


def _validate_runtime_hook_requirements(hook_manager: _HookManager,
                                        loop_type: str) -> None:
    if not hook_manager.has_hook_type('LoggerHook'):
        raise RuntimeError(
            'default_hooks.logger with type LoggerHook is required.')
    if not hook_manager.has_hook_type('ParamSchedulerHook'):
        raise RuntimeError(
            'default_hooks.param_scheduler with type ParamSchedulerHook is required.'
        )
    if not hook_manager.has_hook_type('CheckpointHook'):
        raise RuntimeError(
            'default_hooks.checkpoint with type CheckpointHook is required.')
    if hook_manager.has_hook_type('RuntimeInfoHook'):
        raise NotImplementedError(
            'RuntimeInfoHook is not supported by the simplified train runtime.')

    checkpoint_hook = hook_manager.get_hook('CheckpointHook')
    checkpoint_by_epoch = bool(getattr(checkpoint_hook, 'by_epoch', True))
    if loop_type == 'IterBasedTrainLoop' and checkpoint_by_epoch:
        raise RuntimeError(
            'IterBasedTrainLoop requires CheckpointHook(by_epoch=False).')


def _build_log_processor(cfg) -> _SimpleLogProcessor:
    log_processor_cfg = _to_plain_dict(cfg.get('log_processor', None))
    if log_processor_cfg is None:
        raise KeyError('log_processor config is required.')
    if not isinstance(log_processor_cfg, dict):
        raise TypeError(
            f'log_processor must be a dict, but got {type(log_processor_cfg)}')
    window_size = int(log_processor_cfg.get('window_size', 1))
    by_epoch = bool(log_processor_cfg.get('by_epoch', True))
    return _SimpleLogProcessor(window_size=window_size, by_epoch=by_epoch)


def _build_visualizer(cfg, work_dir, dataset_meta):
    visualizer_cfg = _to_plain_dict(cfg.get('visualizer', None))
    if visualizer_cfg is None:
        raise KeyError('visualizer config is required.')
    if not isinstance(visualizer_cfg, dict):
        raise TypeError(
            f'visualizer must be a dict, but got {type(visualizer_cfg)}')

    visualizer_type = visualizer_cfg.pop('type', None)
    if visualizer_type is None:
        raise KeyError('visualizer.type is required.')
    if dataset_meta is None:
        raise RuntimeError(
            'Unable to resolve dataset metainfo for visualizer initialization.')
    if not isinstance(dataset_meta, dict):
        raise TypeError(
            'Visualizer requires dataset metainfo to be a dict, but got '
            f'{type(dataset_meta)}')

    visualizer_name = visualizer_cfg.pop('name', 'visualizer')
    visualizer_cfg.setdefault('save_dir', work_dir)

    visualizer_cls = VISUALIZERS.get(visualizer_type)
    if visualizer_cls is None:
        raise KeyError(f'Unknown visualizer type: {visualizer_type}')

    visualizer = visualizer_cls.get_instance(visualizer_name, **visualizer_cfg)
    visualizer.dataset_meta = dataset_meta
    visualizer.add_config(cfg)
    return visualizer


def _scheduler_state_dict(schedulers) -> Optional[List[dict]]:
    if not schedulers:
        return None
    return [scheduler.state_dict() for scheduler in schedulers]


def _load_scheduler_state_dict(schedulers, state_dict, checkpoint_path):
    if not schedulers or state_dict is None:
        return

    if not isinstance(state_dict, list):
        raise RuntimeError(
            'Unsupported scheduler state format in checkpoint '
            f'{checkpoint_path}. Expected a list of MMEngine scheduler '
            f'states, but got {type(state_dict)}. '
            'Legacy checkpoints saved by the handwritten scheduler manager '
            'need to be resumed without scheduler state or regenerated.')

    if len(schedulers) != len(state_dict):
        raise RuntimeError(
            'Mismatch between current param schedulers and checkpoint state: '
            f'{len(schedulers)} schedulers in code, {len(state_dict)} '
            f'states in {checkpoint_path}.')

    for scheduler, scheduler_state in zip(schedulers, state_dict):
        scheduler.load_state_dict(scheduler_state)


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Train detection model')
    parser.add_argument('config', help='config file path')
    parser.add_argument('--work-dir', help='working directory')
    parser.add_argument('--resume-from', help='checkpoint path to resume from')
    parser.add_argument('--load-from', help='pretrained checkpoint path')
    parser.add_argument(
        '--device',
        default='cuda',
        help='device for single-process training; distributed training '
        'always resolves the concrete CUDA device from LOCAL_RANK')
    parser.add_argument(
        '--launcher',
        choices=('none', 'pytorch', 'slurm', 'mpi'),
        default='none',
        help='job launcher for distributed training')
    parser.add_argument(
        '--local-rank',
        '--local_rank',
        dest='local_rank',
        type=int,
        default=0,
        help=argparse.SUPPRESS)
    args = parser.parse_args()
    return args


def _init_distributed_runtime(cfg, launcher: str) -> bool:
    if launcher == 'none':
        return False

    if not torch.cuda.is_available():
        raise RuntimeError(
            'Distributed training requires CUDA, but CUDA is not available.')

    env_cfg = _to_plain_dict(cfg.get('env_cfg', {}))
    dist_cfg = env_cfg.get('dist_cfg', {})
    if not isinstance(dist_cfg, dict):
        raise TypeError(
            f'env_cfg.dist_cfg must be a dict, but got {type(dist_cfg)}')

    backend = dist_cfg.get('backend', 'nccl')
    timeout = dist_cfg.get('timeout')
    init_kwargs = dict(backend=backend)
    if timeout is not None:
        init_kwargs['timeout'] = timeout

    init_dist(launcher=launcher, **init_kwargs)
    return True


def _resolve_device(requested_device: str, distributed: bool) -> str:
    if distributed:
        if not requested_device.startswith('cuda'):
            raise ValueError(
                'Distributed training requires a CUDA device. The concrete '
                'GPU is selected from LOCAL_RANK.')
        local_rank = int(os.environ['LOCAL_RANK'])
        return f'cuda:{local_rank}'

    if requested_device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError(
            f'CUDA device requested ({requested_device}) but CUDA is not '
            'available.')
    return requested_device


def _wrap_model_for_distributed_training(model, cfg):
    find_unused_parameters = bool(cfg.get('find_unused_parameters', False))
    local_rank = int(os.environ['LOCAL_RANK'])
    return MMDistributedDataParallel(
        model,
        device_ids=[local_rank],
        broadcast_buffers=False,
        find_unused_parameters=find_unused_parameters)


def build_optimizer_and_wrapper(model, cfg, logger):
    """Build MMEngine optim wrapper from config."""
    if not hasattr(cfg, 'optim_wrapper') or cfg.optim_wrapper is None:
        raise ValueError(
            'Config must define optim_wrapper. Legacy optimizer config is not supported.'
        )

    optim_wrapper_cfg = _to_plain_dict(cfg.optim_wrapper)

    optim_wrapper = build_optim_wrapper(model, optim_wrapper_cfg)
    logger.info(f'Using {type(optim_wrapper).__name__} for training')
    return optim_wrapper


def _get_scheduler_class(scheduler_type: str):
    scheduler_type_name = scheduler_type.split('.')[-1]
    scheduler_catalog = get_explicit_catalog('mmengine.optim')
    if scheduler_type_name in scheduler_catalog:
        return scheduler_catalog[scheduler_type_name]

    raise ValueError(f'Unsupported scheduler type: {scheduler_type}')


def _build_single_scheduler(optim_wrapper, scheduler_cfg, epoch_length: int):
    scheduler_cfg = _to_plain_dict(scheduler_cfg).copy()
    scheduler_type = scheduler_cfg.pop('type')
    scheduler_cls = _get_scheduler_class(scheduler_type)
    convert_to_iter_based = bool(
        scheduler_cfg.pop('convert_to_iter_based', False))

    if scheduler_cfg.get('end', INF) is None:
        scheduler_cfg.pop('end')

    if convert_to_iter_based:
        if not hasattr(scheduler_cls, 'build_iter_from_epoch'):
            raise NotImplementedError(
                f'{scheduler_type} does not support convert_to_iter_based')
        return scheduler_cls.build_iter_from_epoch(
            optim_wrapper, epoch_length=epoch_length, **scheduler_cfg)

    return scheduler_cls(optim_wrapper, **scheduler_cfg)


def build_scheduler(cfg, optim_wrapper, iters_per_epoch):
    """Build MMEngine param schedulers directly from config."""
    scheduler_cfgs = _to_plain_dict(cfg.get('param_scheduler', None))
    if scheduler_cfgs is None:
        return []

    if not isinstance(scheduler_cfgs, list):
        scheduler_cfgs = [scheduler_cfgs]

    return [
        _build_single_scheduler(optim_wrapper, scheduler_cfg, iters_per_epoch)
        for scheduler_cfg in scheduler_cfgs
    ]


def _set_epoch_for_dataloader(dataloader, epoch: int) -> None:
    sampler = getattr(dataloader, 'sampler', None)
    if sampler is not None and hasattr(sampler, 'set_epoch'):
        sampler.set_epoch(epoch)

    batch_sampler = getattr(dataloader, 'batch_sampler', None)
    if batch_sampler is None:
        return

    if hasattr(batch_sampler, 'set_epoch'):
        batch_sampler.set_epoch(epoch)

    inner_sampler = getattr(batch_sampler, 'sampler', None)
    if inner_sampler is not None and hasattr(inner_sampler, 'set_epoch'):
        inner_sampler.set_epoch(epoch)


def _build_dataloader_from_cfg(loader_cfg: Dict[str, Any],
                               dataset,
                               default_shuffle: bool = False,
                               adapt_infinite_sampler: bool = True):
    loader_cfg = _to_plain_dict(loader_cfg)
    if not isinstance(loader_cfg, dict):
        raise TypeError(f'dataloader cfg must be a dict, but got {type(loader_cfg)}')

    batch_size = int(loader_cfg.get('batch_size', 1))
    num_workers = int(loader_cfg.get('num_workers', 0))
    drop_last = bool(loader_cfg.get('drop_last', False))

    sampler_cfg = loader_cfg.get('sampler', None)
    batch_sampler_cfg = loader_cfg.get('batch_sampler', None)
    shuffle = default_shuffle
    if isinstance(sampler_cfg, dict):
        shuffle = bool(sampler_cfg.get('shuffle', False))

    if batch_sampler_cfg is not None and sampler_cfg is None:
        sampler_cfg = dict(type='DefaultSampler', shuffle=shuffle)

    sampler = build_sampler(
        sampler_cfg, dataset, adapt_infinite_sampler=adapt_infinite_sampler)
    batch_sampler = build_batch_sampler(
        batch_sampler_cfg,
        sampler=sampler,
        batch_size=batch_size,
        drop_last=drop_last)

    loader_kwargs = {}
    passthrough_keys = (
        'persistent_workers',
        'pin_memory',
        'timeout',
        'worker_init_fn',
        'prefetch_factor',
        'pin_memory_device',
    )
    for key in passthrough_keys:
        if key in loader_cfg:
            if key in ('persistent_workers', 'prefetch_factor') and num_workers <= 0:
                continue
            loader_kwargs[key] = loader_cfg[key]

    if batch_sampler is None:
        loader_kwargs['drop_last'] = drop_last

    return build_dataloader(
        dataset=dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=shuffle,
        sampler=sampler,
        batch_sampler=batch_sampler,
        **loader_kwargs)


def _validate_metric_cfg(metric_cfg) -> None:
    if isinstance(metric_cfg, list):
        for item in metric_cfg:
            _validate_metric_cfg(item)
        return

    if not isinstance(metric_cfg, dict):
        raise TypeError(
            f'Each evaluator config must be a dict, but got {type(metric_cfg)}')

    metric_type = str(metric_cfg.get('type', '')).split('.')[-1]
    if metric_type == 'CocoMetric':
        ann_file = metric_cfg.get('ann_file')
        if ann_file is None:
            raise KeyError('CocoMetric requires val_evaluator.ann_file')
        if not os.path.exists(ann_file):
            raise FileNotFoundError(f'Annotation file not found: {ann_file}')

    if 'metrics' in metric_cfg:
        _validate_metric_cfg(metric_cfg['metrics'])


def _build_val_evaluator(cfg):
    val_evaluator_cfg = _to_plain_dict(cfg.get('val_evaluator', None))
    if val_evaluator_cfg is None:
        raise ValueError('Config must provide val_evaluator')

    _validate_metric_cfg(val_evaluator_cfg)

    if isinstance(val_evaluator_cfg, list):
        built_metrics = []
        for metric_cfg in val_evaluator_cfg:
            metric = build_evaluator(metric_cfg)
            if isinstance(metric, Evaluator):
                raise NotImplementedError(
                    'Nested evaluators in val_evaluator list are not '
                    'supported yet.')
            built_metrics.append(metric)
        return Evaluator(built_metrics)

    if not isinstance(val_evaluator_cfg, dict):
        raise TypeError(
            f'val_evaluator must be dict or list, got '
            f'{type(val_evaluator_cfg)}')

    return build_evaluator(val_evaluator_cfg.copy())


def _reset_evaluator_results(evaluator) -> None:
    if isinstance(evaluator, BaseMetric):
        evaluator.results.clear()
        return

    metrics = getattr(evaluator, 'metrics', None)
    if metrics is None:
        return

    for metric in metrics:
        if hasattr(metric, 'results'):
            metric.results.clear()


def _process_eval_batch(evaluator, data_batch, outputs) -> None:
    if isinstance(evaluator, BaseMetric):
        metric_inputs = [
            sample.to_dict() if hasattr(sample, 'to_dict') else sample
            for sample in outputs
        ]
        evaluator.process(data_batch, metric_inputs)
        return

    if isinstance(evaluator, Evaluator):
        evaluator.process(outputs, data_batch)
        return

    raise TypeError(
        f'Unsupported evaluator type: {type(evaluator)}. Expected '
        'BaseMetric or Evaluator.')


def _tensor_to_float(value: Any) -> float:
    if isinstance(value, torch.Tensor):
        return float(value.detach().cpu())
    return float(value)


def _run_train_step(model,
                    data_batch,
                    optim_wrapper,
                    epoch,
                    global_iter,
                    message_hub,
                    update_message_hub_scalars):
    message_hub.update_info('epoch', epoch)
    message_hub.update_info('iter', global_iter)

    log_vars = model.train_step(data_batch, optim_wrapper)
    if update_message_hub_scalars:
        for name, value in log_vars.items():
            message_hub.update_scalar(f'train/{name}', _tensor_to_float(value))
        message_hub.update_scalar('train/lr', optim_wrapper.get_lr()['lr'][0])

    return log_vars, _tensor_to_float(log_vars['loss'])


def train_one_epoch(model,
                    data_loader,
                    optim_wrapper,
                    epoch,
                    global_iter,
                    message_hub,
                    hook_manager,
                    runner,
                    update_message_hub_scalars):
    model.train()
    _set_epoch_for_dataloader(data_loader, epoch)
    total_loss = 0.0
    valid_batches = 0
    num_batches = len(data_loader)

    optim_wrapper.initialize_count_status(
        model, init_counts=global_iter, max_counts=global_iter + num_batches)

    for batch_idx, data_batch in enumerate(data_loader):
        runner.epoch = epoch
        runner.iter = global_iter
        hook_manager.call(
            'before_train_iter',
            runner,
            batch_idx=batch_idx,
            data_batch=data_batch)

        log_vars, loss_value = _run_train_step(
            model=model,
            data_batch=data_batch,
            optim_wrapper=optim_wrapper,
            epoch=epoch,
            global_iter=global_iter,
            message_hub=message_hub,
            update_message_hub_scalars=update_message_hub_scalars)

        hook_manager.call(
            'after_train_iter',
            runner,
            batch_idx=batch_idx,
            data_batch=data_batch,
            outputs=log_vars)

        total_loss += loss_value
        valid_batches += 1
        global_iter += 1

    return total_loss / max(1, valid_batches), global_iter


def _resolve_train_loop_cfg(cfg) -> Dict[str, Any]:
    train_cfg = _to_plain_dict(cfg.get('train_cfg', {}))
    runner_cfg = _to_plain_dict(cfg.get('runner', {}))

    merged_cfg = {}
    if isinstance(runner_cfg, dict):
        merged_cfg.update(runner_cfg)
    if isinstance(train_cfg, dict):
        merged_cfg.update(train_cfg)

    loop_type = str(merged_cfg.get('type', '')).split('.')[-1]
    if not loop_type:
        if 'max_iters' in merged_cfg:
            loop_type = 'IterBasedTrainLoop'
        else:
            loop_type = 'EpochBasedTrainLoop'
    merged_cfg['type'] = loop_type

    if loop_type == 'EpochBasedTrainLoop':
        if 'max_epochs' not in merged_cfg:
            raise KeyError(
                'EpochBasedTrainLoop requires train_cfg.max_epochs or '
                'runner.max_epochs')
    elif loop_type == 'IterBasedTrainLoop':
        if 'max_iters' not in merged_cfg:
            raise KeyError(
                'IterBasedTrainLoop requires train_cfg.max_iters or '
                'runner.max_iters')
    else:
        raise NotImplementedError(
            f'Unsupported train loop type: {loop_type}. '
            'Only EpochBasedTrainLoop and IterBasedTrainLoop are supported.')

    return merged_cfg


def _validate_scheduler_loop_compatibility(loop_type: str,
                                           param_schedulers) -> None:
    if loop_type != 'IterBasedTrainLoop':
        return

    by_epoch_schedulers = [
        type(scheduler).__name__ for scheduler in param_schedulers or []
        if bool(getattr(scheduler, 'by_epoch', True))
    ]
    if by_epoch_schedulers:
        raise ValueError(
            'IterBasedTrainLoop does not support param schedulers with '
            f'by_epoch=True. Please set convert_to_iter_based=True or use '
            f'by_epoch=False schedulers. Got: {by_epoch_schedulers}')


def _create_train_iterator(dataloader, epoch: int) -> Iterator:
    _set_epoch_for_dataloader(dataloader, epoch)
    return iter(dataloader)


def train_by_iter(model,
                  train_dataloader,
                  val_dataloader,
                  val_dataset,
                  optim_wrapper,
                  message_hub,
                  logger,
                  cfg,
                  max_iters,
                  val_interval,
                  start_iter,
                  hook_manager,
                  runner,
                  update_message_hub_scalars):
    model.train()
    iters_per_epoch = max(1, len(train_dataloader))
    current_epoch = start_iter // iters_per_epoch
    message_hub.update_info('epoch', current_epoch)
    message_hub.update_info('iter', start_iter)

    train_iterator = _create_train_iterator(train_dataloader, current_epoch)
    optim_wrapper.initialize_count_status(
        model, init_counts=start_iter, max_counts=max_iters)

    epoch_loss = 0.0
    epoch_batches = 0
    global_iter = start_iter

    logger.info(
        f'Starting IterBasedTrainLoop: max_iters={max_iters}, '
        f'iters_per_epoch={iters_per_epoch}, start_iter={start_iter}')

    while global_iter < max_iters:
        pseudo_epoch = global_iter // iters_per_epoch
        if pseudo_epoch != current_epoch:
            logger.info(
                f'Pseudo epoch {current_epoch + 1} completed, average loss: '
                f'{epoch_loss / max(1, epoch_batches):.4f}')
            current_epoch = pseudo_epoch
            epoch_loss = 0.0
            epoch_batches = 0
            message_hub.update_info('epoch', current_epoch)

        try:
            data_batch = next(train_iterator)
        except StopIteration:
            train_iterator = _create_train_iterator(train_dataloader,
                                                    current_epoch)
            data_batch = next(train_iterator)

        runner.epoch = current_epoch
        runner.iter = global_iter
        inner_batch_idx = global_iter % iters_per_epoch

        hook_manager.call(
            'before_train_iter',
            runner,
            batch_idx=inner_batch_idx,
            data_batch=data_batch)

        log_vars, loss_value = _run_train_step(
            model=model,
            data_batch=data_batch,
            optim_wrapper=optim_wrapper,
            epoch=current_epoch,
            global_iter=global_iter,
            message_hub=message_hub,
            update_message_hub_scalars=update_message_hub_scalars)

        hook_manager.call(
            'after_train_iter',
            runner,
            batch_idx=inner_batch_idx,
            data_batch=data_batch,
            outputs=log_vars)

        global_iter += 1
        epoch_loss += loss_value
        epoch_batches += 1

        if ((global_iter % max(1, val_interval) == 0) or
                (global_iter == max_iters)):
            logger.info(f'Start validation at iter {global_iter}...')
            runner.iter = global_iter
            runner.epoch = current_epoch
            last_val_metrics = validate_model(
                model,
                val_dataloader,
                logger,
                cfg,
                val_dataset,
                hook_manager=hook_manager,
                runner=runner)
            last_val_map = _extract_primary_map(last_val_metrics)
            if last_val_map is None:
                logger.warning(
                    'Validation metrics are empty or missing mAP keys; '
                    'skipping Validation mAP logging for this round.')
            else:
                logger.info(f'Validation mAP: {last_val_map:.6f}')
            logger.info('-' * 60)

    logger.info(
        f'Pseudo epoch {current_epoch + 1} completed, average loss: '
        f'{epoch_loss / max(1, epoch_batches):.4f}')


def validate_model(model,
                   dataloader,
                   logger,
                   cfg,
                   dataset,
                   hook_manager,
                   runner):
    """Evaluate model via BaseModel.val_step + evaluator.process/evaluate."""
    evaluator = _build_val_evaluator(cfg)
    dataset_meta = _resolve_dataset_meta(dataset, dataloader)
    if isinstance(dataset_meta, list) and dataset_meta:
        if evaluator.__class__.__name__ != 'MultiDatasetsEvaluator':
            raise ValueError(
                'dataset_meta is a list, but evaluator is not '
                'MultiDatasetsEvaluator. Please align dataset/evaluator '
                'types explicitly.')
    if hasattr(evaluator, 'dataset_meta') and dataset_meta is not None:
        evaluator.dataset_meta = dataset_meta

    _reset_evaluator_results(evaluator)

    model.eval()
    try:
        hook_manager.call('before_val', runner)
        hook_manager.call('before_val_epoch', runner)

        with torch.no_grad():
            for batch_idx, data_batch in enumerate(dataloader):
                hook_manager.call(
                    'before_val_iter',
                    runner,
                    batch_idx=batch_idx,
                    data_batch=data_batch)
                outputs = model.val_step(data_batch)
                _process_eval_batch(evaluator, data_batch, outputs)
                hook_manager.call(
                    'after_val_iter',
                    runner,
                    batch_idx=batch_idx,
                    data_batch=data_batch,
                    outputs=outputs)

        metrics = evaluator.evaluate(size=len(dataloader.dataset))

        metric_items = []
        for name, value in metrics.items():
            if isinstance(value, (int, float)):
                runner.message_hub.update_scalar(f'val/{name}', float(value))
                metric_items.append(f'{name}: {float(value):.6f}')
            else:
                metric_items.append(f'{name}: {value}')
        logger.info('Validation metrics -> ' + ', '.join(metric_items))

        hook_manager.call('after_val_epoch', runner, metrics=metrics)

        return metrics
    finally:
        hook_manager.call('after_val', runner)
        model.train()


def _extract_primary_map(metrics: Dict[str, Any]) -> Optional[float]:
    if not metrics:
        return None

    preferred_keys = ('bbox_mAP', 'mAP')
    for key in preferred_keys:
        if key in metrics:
            return float(metrics[key])

    for name, value in metrics.items():
        if str(name).endswith('/bbox_mAP') or str(name).endswith('bbox_mAP'):
            return float(value)

    for name, value in metrics.items():
        if str(name).endswith('/mAP') or str(name).endswith('mAP'):
            return float(value)

    return None


def _resolve_dataset_meta(dataset, dataloader) -> Any:
    """Resolve dataset metainfo from common wrapper structures."""
    queue = [dataset, getattr(dataloader, 'dataset', None)]
    visited = set()

    while queue:
        ds = queue.pop(0)
        if ds is None:
            continue
        ds_id = id(ds)
        if ds_id in visited:
            continue
        visited.add(ds_id)

        if hasattr(ds, 'metainfo'):
            meta = ds.metainfo
            if meta is not None:
                return meta

        child = getattr(ds, 'dataset', None)
        if child is not None:
            queue.append(child)

        children = getattr(ds, 'datasets', None)
        if isinstance(children, (list, tuple)):
            queue.extend(children)

    return None


def main():
    args = parse_args()
    cfg = Config.fromfile(args.config)
    distributed = _init_distributed_runtime(cfg, args.launcher)
    cfg.device = _resolve_device(str(args.device), distributed)

    config_name = os.path.splitext(os.path.basename(args.config))[0]
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

    base_work_dir = args.work_dir or cfg.get('work_dir', './work_dirs')
    if not base_work_dir:
        base_work_dir = './work_dirs'

    # Create per-run directory: <base>/<config>/<timestamp>.
    if os.path.basename(os.path.normpath(base_work_dir)) == config_name:
        cfg.work_dir = os.path.join(base_work_dir, timestamp)
    else:
        cfg.work_dir = os.path.join(base_work_dir, config_name, timestamp)
    os.makedirs(cfg.work_dir, exist_ok=True)

    log_file = os.path.join(cfg.work_dir, 'train.log')
    logger = MMLogger.get_instance(
        name='Detector',
        logger_name='Detector',
        log_file=log_file,
        log_level=logging.INFO,
        distributed=False)
    logger.info(f'Starting training, config: {args.config}')
    logger.info(f'Using device: {cfg.device}')
    if distributed:
        logger.info(
            f'Distributed training enabled: rank={os.environ["RANK"]}, '
            f'world_size={os.environ["WORLD_SIZE"]}, '
            f'local_rank={os.environ["LOCAL_RANK"]}')

    # Runtime checkpoint options (CLI has higher priority than config).
    resume_from = args.resume_from or cfg.get('resume_from', None)
    load_from = args.load_from or cfg.get('load_from', None)
    checkpoint_cfg = _to_plain_dict(cfg.get('checkpoint_cfg', {}))
    resume_strict = bool(checkpoint_cfg.get('resume_strict',
                                            cfg.get('resume_strict', True)))
    load_strict = bool(checkpoint_cfg.get('load_strict',
                                          cfg.get('load_strict', True)))

    logger.info('Building model...')
    model = build_detector(cfg.model)
    model = model.to(cfg.device)

    if resume_from is None:
        if hasattr(model, 'init_weights'):
            logger.info('Initializing model weights...')
            model.init_weights()

    if distributed:
        model = _wrap_model_for_distributed_training(model, cfg)

    train_loop_cfg = _resolve_train_loop_cfg(cfg)
    loop_type = train_loop_cfg['type']
    val_interval = int(train_loop_cfg.get('val_interval', 1))

    logger.info('Building data loaders...')
    train_dl_cfg = _to_plain_dict(cfg.get('train_dataloader', None))
    val_dl_cfg = _to_plain_dict(cfg.get('val_dataloader', None))
    if train_dl_cfg is None or val_dl_cfg is None:
        raise KeyError(
            'Config must define train_dataloader and val_dataloader.')

    train_dataset_cfg = train_dl_cfg['dataset']
    val_dataset_cfg = val_dl_cfg['dataset']
    train_dataset = build_dataset(train_dataset_cfg)
    val_dataset = build_dataset(val_dataset_cfg)

    train_dataloader = _build_dataloader_from_cfg(
        train_dl_cfg,
        train_dataset,
        default_shuffle=True,
        adapt_infinite_sampler=(loop_type != 'IterBasedTrainLoop'))
    val_dataloader = _build_dataloader_from_cfg(
        val_dl_cfg, val_dataset, default_shuffle=False)

    visualizer_dataset_meta = _resolve_dataset_meta(val_dataset, val_dataloader)
    if visualizer_dataset_meta is None:
        visualizer_dataset_meta = _resolve_dataset_meta(train_dataset,
                                                        train_dataloader)
    visualizer = _build_visualizer(
        cfg, work_dir=cfg.work_dir, dataset_meta=visualizer_dataset_meta)

    optim_wrapper = build_optimizer_and_wrapper(model, cfg, logger)
    param_schedulers = build_scheduler(
        cfg, optim_wrapper=optim_wrapper, iters_per_epoch=len(train_dataloader))
    _validate_scheduler_loop_compatibility(loop_type, param_schedulers)
    if param_schedulers:
        scheduler_names = ', '.join(
            type(scheduler).__name__ for scheduler in param_schedulers)
        logger.info(f'Built param schedulers: {scheduler_names}')

    log_processor = _build_log_processor(cfg)

    message_hub = MessageHub.get_instance('fundet_train')
    message_hub.update_info('epoch', 0)
    message_hub.update_info('iter', 0)

    if loop_type == 'IterBasedTrainLoop':
        max_iters = int(train_loop_cfg['max_iters'])
        max_epochs = max(1, ceil(max_iters / max(1, len(train_dataloader))))
    else:
        max_epochs = int(train_loop_cfg['max_epochs'])
        max_iters = max_epochs * max(1, len(train_dataloader))

    hook_manager = _build_runtime_hooks(cfg, logger)
    runner = _LightRunner(
        model=model,
        cfg=cfg,
        work_dir=cfg.work_dir,
        logger=logger,
        message_hub=message_hub,
        optim_wrapper=optim_wrapper,
        param_schedulers=param_schedulers,
        log_processor=log_processor,
        visualizer=visualizer,
        train_dataloader=train_dataloader,
        val_dataloader=val_dataloader,
        hook_manager=hook_manager,
        max_epochs=max_epochs,
        max_iters=max_iters,
        timestamp=timestamp)
    _validate_runtime_hook_requirements(hook_manager, loop_type)
    hook_manager.call('before_run', runner)

    start_epoch = 0
    global_iter = 0
    loaded_checkpoint = None
    if resume_from is not None:
        logger.info(f'Resuming training from: {resume_from}')
        checkpoint = load_model_checkpoint(
            model,
            resume_from,
            map_location='cpu',
            strict=resume_strict,
            logger=logger)
        loaded_checkpoint = checkpoint

        if checkpoint.get('optim_wrapper') is None:
            raise KeyError(
                f'Resume checkpoint {resume_from} is missing optim_wrapper state.')
        optim_wrapper.load_state_dict(checkpoint['optim_wrapper'])

        if param_schedulers and checkpoint.get('scheduler') is None:
            raise KeyError(
                f'Resume checkpoint {resume_from} is missing scheduler state.')
        _load_scheduler_state_dict(param_schedulers, checkpoint.get('scheduler'),
                                   resume_from)

        if checkpoint.get('message_hub') is None:
            raise KeyError(
                f'Resume checkpoint {resume_from} is missing message_hub state.')
        message_hub.load_state_dict(checkpoint['message_hub'])

        start_epoch = int(checkpoint.get('epoch', 0))
        global_iter = int(
            checkpoint.get('iter', start_epoch * len(train_dataloader)))
        logger.info(f'Resumed at epoch={start_epoch}, iter={global_iter}')
        runner._resume = True
    elif load_from is not None:
        logger.info(f'Loading pretrained weights from: {load_from}')
        loaded_checkpoint = load_model_checkpoint(
            model,
            load_from,
            map_location='cpu',
            strict=load_strict,
            logger=logger)

    if loaded_checkpoint is not None:
        hook_manager.call(
            'after_load_checkpoint', runner, checkpoint=loaded_checkpoint)

    message_hub.update_info('epoch', start_epoch)
    message_hub.update_info('iter', global_iter)
    runner.epoch = start_epoch
    runner.iter = global_iter
    hook_manager.call('before_train', runner)

    logger.info(f'Starting training loop with type: {loop_type}')

    if loop_type == 'IterBasedTrainLoop':
        train_by_iter(
            model=model,
            train_dataloader=train_dataloader,
            val_dataloader=val_dataloader,
            val_dataset=val_dataset,
            optim_wrapper=optim_wrapper,
            message_hub=message_hub,
            logger=logger,
            cfg=cfg,
            max_iters=max_iters,
            val_interval=val_interval,
            start_iter=global_iter,
            hook_manager=hook_manager,
            runner=runner,
            update_message_hub_scalars=True)
    else:
        for epoch in range(start_epoch, max_epochs):
            epoch_for_log = epoch + 1
            message_hub.update_info('epoch', epoch)
            logger.info(f'Epoch {epoch_for_log}/{max_epochs} started')
            runner.epoch = epoch
            runner.iter = global_iter
            hook_manager.call('before_train_epoch', runner)

            avg_loss, global_iter = train_one_epoch(
                model=model,
                data_loader=train_dataloader,
                optim_wrapper=optim_wrapper,
                epoch=epoch,
                global_iter=global_iter,
                message_hub=message_hub,
                hook_manager=hook_manager,
                runner=runner,
                update_message_hub_scalars=True)

            runner.epoch = epoch
            runner.iter = global_iter
            hook_manager.call('after_train_epoch', runner)

            logger.info(
                f'Epoch {epoch_for_log} training done, average loss: {avg_loss:.4f}'
            )

            if (epoch_for_log % max(1, val_interval)) == 0:
                logger.info(f'Start validation at epoch {epoch_for_log}...')
                runner.epoch = epoch_for_log
                runner.iter = global_iter
                val_metrics = validate_model(
                    model,
                    val_dataloader,
                    logger,
                    cfg,
                    val_dataset,
                    hook_manager=hook_manager,
                    runner=runner)
                val_map = _extract_primary_map(val_metrics)
                if val_map is None:
                    logger.warning(
                        'Validation metrics are empty or missing mAP keys; '
                        'skipping Validation mAP logging for this round.')
                else:
                    logger.info(f'Validation mAP: {val_map:.6f}')

            logger.info(f'Epoch {epoch_for_log} completed')
            logger.info('-' * 60)

    hook_manager.call('after_train', runner)
    hook_manager.call('after_run', runner)
    logger.info('Training completed!')


if __name__ == '__main__':
    try:
        main()
    finally:
        if (torch.distributed.is_available()
                and torch.distributed.is_initialized()):
            torch.distributed.destroy_process_group()
