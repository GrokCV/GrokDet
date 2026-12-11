"""Runtime component builders and config adapters."""

import os
from typing import Any, Dict, Optional

import backends
from mmengine.evaluator import BaseMetric, Evaluator

from utils.builder import (build_batch_sampler, build_dataloader,
                           build_evaluator, build_sampler)
from utils.explicit_catalogs import get_explicit_catalog

from .common import to_plain_dict
from .log_processor import SimpleLogProcessor

INF = int(1e9)


def build_log_processor(cfg) -> SimpleLogProcessor:
    log_processor_cfg = to_plain_dict(cfg.get('log_processor', None))
    if log_processor_cfg is None:
        raise KeyError('log_processor config is required.')
    if not isinstance(log_processor_cfg, dict):
        raise TypeError(
            f'log_processor must be a dict, but got {type(log_processor_cfg)}')
    processor_type = str(log_processor_cfg.get('type', 'LogProcessor')).split(
        '.')[-1]
    if processor_type != 'LogProcessor':
        raise NotImplementedError(
            f'Unsupported log_processor type: {processor_type}. '
            'This runtime only supports explicit LogProcessor-compatible '
            'formatting via SimpleLogProcessor.')
    window_size = int(log_processor_cfg.get('window_size', 1))
    by_epoch = bool(log_processor_cfg.get('by_epoch', True))
    mean_pattern = log_processor_cfg.get(
        'mean_pattern', r'.*(loss|time|data_time|grad_norm).*')
    return SimpleLogProcessor(
        window_size=window_size,
        by_epoch=by_epoch,
        mean_pattern=mean_pattern)


def build_visualizer(cfg, work_dir, dataset_meta):
    visualizer_cfg = to_plain_dict(cfg.get('visualizer', None))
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

    if isinstance(visualizer_type, type):
        visualizer_cls = visualizer_type
    else:
        visualizer_type_name = (visualizer_type.split('.')[-1]
                                if isinstance(visualizer_type, str) else None)
        visualizer_cls = get_explicit_catalog('visualization').get(
            visualizer_type_name)
    if visualizer_cls is None:
        raise KeyError(f'Unknown visualizer type: {visualizer_type}')

    visualizer = visualizer_cls.get_instance(visualizer_name, **visualizer_cfg)
    visualizer.dataset_meta = dataset_meta
    visualizer.add_config(cfg)
    return visualizer


def build_optimizer_and_wrapper(model, cfg, logger):
    """Build backend-specific optim wrapper from config."""
    if not hasattr(cfg, 'optim_wrapper') or cfg.optim_wrapper is None:
        raise ValueError(
            'Config must define optim_wrapper. Legacy optimizer config is not supported.'
        )

    optim_wrapper_cfg = to_plain_dict(cfg.optim_wrapper)
    return backends.build_optim_wrapper(model, optim_wrapper_cfg, logger=logger)


def get_scheduler_class(scheduler_type: str):
    scheduler_type_name = scheduler_type.split('.')[-1]
    scheduler_catalog = get_explicit_catalog('mmengine.optim')
    if scheduler_type_name in scheduler_catalog:
        return scheduler_catalog[scheduler_type_name]

    raise ValueError(f'Unsupported scheduler type: {scheduler_type}')


def build_single_scheduler(optim_wrapper, scheduler_cfg, epoch_length: int):
    scheduler_cfg = to_plain_dict(scheduler_cfg).copy()
    scheduler_type = scheduler_cfg.pop('type')
    scheduler_cls = get_scheduler_class(scheduler_type)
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
    scheduler_cfgs = to_plain_dict(cfg.get('param_scheduler', None))
    if scheduler_cfgs is None:
        return []

    if not isinstance(scheduler_cfgs, list):
        scheduler_cfgs = [scheduler_cfgs]

    return [
        build_single_scheduler(optim_wrapper, scheduler_cfg, iters_per_epoch)
        for scheduler_cfg in scheduler_cfgs
    ]


def set_epoch_for_dataloader(dataloader, epoch: int) -> None:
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


def ensure_non_empty_dataloader(dataloader, name: str) -> None:
    num_batches = len(dataloader)
    if num_batches <= 0:
        raise ValueError(
            f'{name} produced zero batches. Check dataset length, batch_size, '
            'drop_last, sampler, and batch_sampler explicitly.')


def build_dataloader_from_cfg(loader_cfg: Dict[str, Any],
                              dataset,
                              default_shuffle: bool = False,
                              *,
                              finite_sampler_required_by: Optional[str] = None,
                              device: Optional[str] = None):
    loader_cfg = to_plain_dict(loader_cfg)
    if not isinstance(loader_cfg, dict):
        raise TypeError(f'dataloader cfg must be a dict, but got {type(loader_cfg)}')

    batch_size = int(loader_cfg.get('batch_size', 1))
    num_workers = int(loader_cfg.get('num_workers', 0))
    drop_last = bool(loader_cfg.get('drop_last', False))

    sampler_cfg = loader_cfg.get('sampler', None)
    batch_sampler_cfg = loader_cfg.get('batch_sampler', None)
    if sampler_cfg is None:
        raise KeyError(
            'dataloader.sampler is required. Set it explicitly, e.g. '
            'dict(type="DefaultSampler", shuffle=True/False).')
    shuffle = default_shuffle
    if isinstance(sampler_cfg, dict):
        shuffle = bool(sampler_cfg.get('shuffle', False))

    sampler = build_sampler(sampler_cfg, dataset)
    if finite_sampler_required_by and getattr(sampler, 'is_infinite', False):
        raise ValueError(
            f'{finite_sampler_required_by} requires a finite sampler, but '
            f'{type(sampler).__name__} yields indefinitely. Use a finite '
            'sampler or use the infinite sampler for iteration-based training.')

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

    if 'pin_memory' not in loader_kwargs and backends.default_pin_memory(device):
        loader_kwargs['pin_memory'] = True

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


def validate_metric_cfg(metric_cfg) -> None:
    if isinstance(metric_cfg, list):
        for item in metric_cfg:
            validate_metric_cfg(item)
        return

    if not isinstance(metric_cfg, dict):
        raise TypeError(
            f'Each evaluator config must be a dict, but got {type(metric_cfg)}')

    ann_file = metric_cfg.get('ann_file')
    if (isinstance(ann_file, str) and ann_file
            and not metric_cfg.get('backend_args')
            and '://' not in ann_file
            and not os.path.exists(ann_file)):
        raise FileNotFoundError(f'Annotation file not found: {ann_file}')

    if 'metrics' in metric_cfg:
        validate_metric_cfg(metric_cfg['metrics'])


def build_val_evaluator(cfg):
    val_evaluator_cfg = to_plain_dict(cfg.get('val_evaluator', None))
    if val_evaluator_cfg is None:
        raise ValueError('Config must provide val_evaluator')

    validate_metric_cfg(val_evaluator_cfg)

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


def reset_evaluator_results(evaluator) -> None:
    if isinstance(evaluator, BaseMetric):
        evaluator.results.clear()
        return

    metrics = getattr(evaluator, 'metrics', None)
    if metrics is None:
        return

    for metric in metrics:
        if hasattr(metric, 'results'):
            metric.results.clear()


def set_evaluator_dataset_meta(evaluator, dataset_meta) -> None:
    if isinstance(dataset_meta, list) and dataset_meta:
        if not getattr(evaluator, 'supports_multi_dataset_meta', False):
            raise ValueError(
                'dataset_meta is a list, but evaluator does not support '
                'multi-dataset metainfo (expected MultiDatasetsEvaluator or '
                'an evaluator with supports_multi_dataset_meta=True).')
    if hasattr(evaluator, 'dataset_meta') and dataset_meta is not None:
        evaluator.dataset_meta = dataset_meta


def resolve_evaluation_size(dataloader, dataset) -> int:
    sampler = getattr(dataloader, 'sampler', None)
    if sampler is None:
        batch_sampler = getattr(dataloader, 'batch_sampler', None)
        sampler = getattr(batch_sampler, 'sampler', None)
    eval_size = getattr(sampler, 'evaluation_size', None)
    if eval_size is not None:
        return int(eval_size)
    return len(dataset)


def process_eval_batch(evaluator, data_batch, outputs) -> None:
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


def resolve_train_loop_cfg(cfg) -> Dict[str, Any]:
    train_cfg = to_plain_dict(cfg.get('train_cfg', {}))
    runner_cfg = to_plain_dict(cfg.get('runner', {}))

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
        if int(merged_cfg['max_epochs']) <= 0:
            raise ValueError('EpochBasedTrainLoop requires max_epochs > 0')
    elif loop_type == 'IterBasedTrainLoop':
        if 'max_iters' not in merged_cfg:
            raise KeyError(
                'IterBasedTrainLoop requires train_cfg.max_iters or '
                'runner.max_iters')
        if int(merged_cfg['max_iters']) <= 0:
            raise ValueError('IterBasedTrainLoop requires max_iters > 0')
    else:
        raise NotImplementedError(
            f'Unsupported train loop type: {loop_type}. '
            'Only EpochBasedTrainLoop and IterBasedTrainLoop are supported.')

    return merged_cfg


def validate_scheduler_loop_compatibility(loop_type: str,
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
