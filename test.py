"""Test/evaluation entry for the lightweight runtime.

Usage:
    Single GPU / CPU:
        python test.py <config.py> <checkpoint.pth> --device cuda:0

    Multi GPU on one node:
        torchrun --nproc_per_node=4 test.py <config.py> <checkpoint.pth> \
            --launcher pytorch
"""

import argparse
import json
import logging
import os
import sys
from datetime import datetime

import numpy as np
import torch

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from mmengine.config import Config, DictAction
from mmengine.evaluator import BaseMetric, Evaluator
from mmengine.logging import MMLogger, MessageHub
from mmengine.runner import load_checkpoint
from mmengine.utils.dl_utils import set_multi_processing

from runtime.builders import (build_dataloader_from_cfg, process_eval_batch,
                              reset_evaluator_results, validate_metric_cfg)
from runtime.common import require_dataset_meta, to_plain_dict
from runtime.dist import (barrier, init_distributed_runtime, resolve_device,
                          sync_string_from_rank0,
                          wrap_model_for_distributed_training)
from utils.builder import build_dataset, build_evaluator


def parse_args():
    parser = argparse.ArgumentParser(description='Test a detection model')
    parser.add_argument('config', help='test config file path')
    parser.add_argument('checkpoint', help='checkpoint file')
    parser.add_argument('--work-dir', help='directory to save test logs/metrics')
    parser.add_argument(
        '--out',
        type=str,
        help='dump predictions to a .pkl/.pickle file for offline evaluation')
    parser.add_argument(
        '--device',
        default='cuda',
        help='device for single-process testing; distributed testing always '
        'resolves the concrete CUDA device from LOCAL_RANK')
    parser.add_argument(
        '--launcher',
        choices=('none', 'pytorch', 'slurm', 'mpi'),
        default='none',
        help='job launcher')
    parser.add_argument(
        '--cfg-options',
        nargs='+',
        action=DictAction,
        help='override config options, e.g. key=value or key="[a,b]"')
    parser.add_argument(
        '--local-rank',
        '--local_rank',
        dest='local_rank',
        type=int,
        default=0,
        help=argparse.SUPPRESS)
    parser.add_argument(
        '--load-strict',
        action='store_true',
        help='load checkpoint with strict=True; default follows '
        'checkpoint_cfg.load_strict or cfg.load_strict, falling back to True')
    parser.add_argument(
        '--no-load-strict',
        action='store_true',
        help='load checkpoint with strict=False')
    return parser.parse_args()


def prepare_work_dir(cfg, config_path: str, work_dir, timestamp: str) -> None:
    config_name = os.path.splitext(os.path.basename(config_path))[0]
    base_work_dir = work_dir or cfg.get('work_dir', None)
    if not base_work_dir:
        base_work_dir = './work_dirs'

    if os.path.basename(os.path.normpath(base_work_dir)) == config_name:
        cfg.work_dir = os.path.join(base_work_dir, timestamp)
    else:
        cfg.work_dir = os.path.join(base_work_dir, config_name, timestamp)
    os.makedirs(cfg.work_dir, exist_ok=True)


def build_logger(work_dir):
    log_file = os.path.join(work_dir, 'test.log')
    return MMLogger.get_instance(
        name='DetectorTest',
        logger_name='DetectorTest',
        log_file=log_file,
        log_level=logging.INFO,
        distributed=False)


def setup_runtime_environment(cfg, distributed: bool) -> None:
    env_cfg = to_plain_dict(cfg.get('env_cfg', {}))
    if not isinstance(env_cfg, dict):
        raise TypeError(f'env_cfg must be a dict, but got {type(env_cfg)}')

    mp_cfg = env_cfg.get('mp_cfg', {})
    if not isinstance(mp_cfg, dict):
        raise TypeError(f'env_cfg.mp_cfg must be a dict, but got {type(mp_cfg)}')

    set_multi_processing(
        mp_start_method=mp_cfg.get('mp_start_method', 'fork'),
        opencv_num_threads=int(mp_cfg.get('opencv_num_threads', 0)),
        distributed=distributed)
    torch.backends.cudnn.benchmark = bool(
        env_cfg.get('cudnn_benchmark', False))


def resolve_load_strict(args, cfg) -> bool:
    if args.load_strict and args.no_load_strict:
        raise ValueError('--load-strict and --no-load-strict are mutually exclusive')
    if args.load_strict:
        return True
    if args.no_load_strict:
        return False

    checkpoint_cfg = to_plain_dict(cfg.get('checkpoint_cfg', {}))
    return bool(checkpoint_cfg.get('load_strict', cfg.get('load_strict', True)))


def build_model(cfg, checkpoint: str, logger, load_strict: bool, distributed: bool):
    logger.info('Building model...')
    from utils.builder import build_detector

    model = build_detector(cfg.model)
    checkpoint_data = load_checkpoint(
        model,
        checkpoint,
        map_location='cpu',
        strict=load_strict,
        logger=logger)
    model = model.to(cfg.device)
    if distributed:
        model = wrap_model_for_distributed_training(model, cfg)
    return model, checkpoint_data


def resolve_test_dataloader_cfg(cfg):
    dataloader_cfg = to_plain_dict(cfg.get('test_dataloader', None))
    if dataloader_cfg is None:
        dataloader_cfg = to_plain_dict(cfg.get('val_dataloader', None))
    if dataloader_cfg is None:
        raise KeyError('Config must define test_dataloader or val_dataloader.')
    return dataloader_cfg


def build_test_dataloader(cfg, logger):
    dataloader_cfg = resolve_test_dataloader_cfg(cfg)
    dataset = build_dataset(dataloader_cfg['dataset'])
    dataloader = build_dataloader_from_cfg(
        dataloader_cfg, dataset, default_shuffle=False)
    if len(dataloader) <= 0:
        raise ValueError('test_dataloader produced zero batches.')
    logger.info(
        f'Built test dataloader: dataset={type(dataset).__name__}, '
        f'batches={len(dataloader)}')
    return dataset, dataloader


def resolve_test_evaluator_cfg(cfg):
    evaluator_cfg = to_plain_dict(cfg.get('test_evaluator', None))
    if evaluator_cfg is None:
        evaluator_cfg = to_plain_dict(cfg.get('val_evaluator', None))
    if evaluator_cfg is None:
        raise KeyError('Config must define test_evaluator or val_evaluator.')
    return evaluator_cfg


def build_test_evaluator(cfg, out_file=None):
    evaluator_cfg = resolve_test_evaluator_cfg(cfg)
    validate_metric_cfg(evaluator_cfg)

    metrics = []
    if isinstance(evaluator_cfg, list):
        for metric_cfg in evaluator_cfg:
            metric = build_evaluator(metric_cfg)
            if isinstance(metric, Evaluator):
                raise NotImplementedError(
                    'Nested evaluators in test_evaluator list are not supported.')
            metrics.append(metric)
    elif isinstance(evaluator_cfg, dict):
        metric = build_evaluator(evaluator_cfg)
        if isinstance(metric, Evaluator):
            metrics.extend(metric.metrics)
        else:
            metrics.append(metric)
    else:
        raise TypeError(
            f'test_evaluator must be dict or list, got {type(evaluator_cfg)}')

    if out_file is not None:
        if not out_file.endswith(('.pkl', '.pickle')):
            raise ValueError('--out must end with .pkl or .pickle')
        metrics.append(
            build_evaluator(
                dict(type='DumpDetResults', out_file_path=out_file)))

    if len(metrics) == 1:
        return metrics[0]
    return Evaluator(metrics)


def set_dataset_meta(evaluator, dataset, dataloader):
    dataset_meta = require_dataset_meta(
        dataset, dataloader, 'test_dataloader.dataset')
    if hasattr(evaluator, 'dataset_meta') and dataset_meta is not None:
        evaluator.dataset_meta = dataset_meta
    return dataset_meta


def to_jsonable(value):
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu()
        if value.numel() == 1:
            return value.item()
        return value.tolist()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: to_jsonable(val) for key, val in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in value]
    return value


def metrics_to_jsonable(metrics):
    return {key: to_jsonable(value) for key, value in metrics.items()}


def run_test(model, dataloader, dataset, evaluator, logger, work_dir):
    reset_evaluator_results(evaluator)
    set_dataset_meta(evaluator, dataset, dataloader)

    model.eval()
    message_hub = MessageHub.get_instance('fundet_test')
    message_hub.update_info('iter', 0)

    logger.info('Starting testing...')
    with torch.no_grad():
        for batch_idx, data_batch in enumerate(dataloader):
            message_hub.update_info('iter', batch_idx)
            outputs = model.test_step(data_batch)
            process_eval_batch(evaluator, data_batch, outputs)
            if (batch_idx + 1) % 50 == 0 or (batch_idx + 1) == len(dataloader):
                logger.info(f'Test [{batch_idx + 1}/{len(dataloader)}]')

    metrics = evaluator.evaluate(size=len(dataset))
    metric_items = []
    for name, value in metrics.items():
        if isinstance(value, (int, float)):
            metric_items.append(f'{name}: {float(value):.6f}')
        else:
            metric_items.append(f'{name}: {value}')
    logger.info('Test metrics -> ' + ', '.join(metric_items))

    metrics_file = os.path.join(work_dir, 'test_metrics.json')
    with open(metrics_file, 'w', encoding='utf-8') as f:
        json.dump(metrics_to_jsonable(metrics), f, indent=2, ensure_ascii=False)
    logger.info(f'Test metrics saved to {metrics_file}')
    return metrics


def main():
    args = parse_args()
    if 'LOCAL_RANK' not in os.environ:
        os.environ['LOCAL_RANK'] = str(args.local_rank)

    cfg = Config.fromfile(args.config)
    if args.cfg_options is not None:
        cfg.merge_from_dict(args.cfg_options)

    requested_distributed = args.launcher != 'none'
    setup_runtime_environment(cfg, requested_distributed)
    distributed = init_distributed_runtime(cfg, args.launcher)
    timestamp = sync_string_from_rank0(
        datetime.now().strftime('%Y%m%d_%H%M%S'), distributed)
    cfg.device = resolve_device(str(args.device), distributed)
    prepare_work_dir(cfg, args.config, args.work_dir, timestamp)
    barrier(distributed)

    logger = build_logger(cfg.work_dir)
    logger.info(f'Starting testing, config: {args.config}')
    logger.info(f'Checkpoint: {args.checkpoint}')
    logger.info(f'Using device: {cfg.device}')
    if distributed:
        logger.info(
            f'Distributed testing enabled: rank={os.environ["RANK"]}, '
            f'world_size={os.environ["WORLD_SIZE"]}, '
            f'local_rank={os.environ["LOCAL_RANK"]}')

    load_strict = resolve_load_strict(args, cfg)
    model, _ = build_model(
        cfg=cfg,
        checkpoint=args.checkpoint,
        logger=logger,
        load_strict=load_strict,
        distributed=distributed)
    dataset, dataloader = build_test_dataloader(cfg, logger)
    evaluator = build_test_evaluator(cfg, out_file=args.out)
    run_test(model, dataloader, dataset, evaluator, logger, cfg.work_dir)


if __name__ == '__main__':
    try:
        main()
    finally:
        if (torch.distributed.is_available()
                and torch.distributed.is_initialized()):
            torch.distributed.destroy_process_group()
