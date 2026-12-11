"""PyTorch backend implementation for GrokDet.

Thin pass-through to existing PyTorch / MMEngine / MMCV facilities so the
PyTorch execution path retains 100% behavioral compatibility.
"""

import os
import random
from typing import Any, Dict, List, Optional, Sequence, Type

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import (BatchSampler as BatchSamplerBase,
                              DataLoader,
                              Dataset as DatasetBase,
                              Sampler as SamplerBase)

from .catalog_tables import PYTORCH_CATALOG_MODULES
from .checkpoint import scheduler_state_dict

NAME = 'pytorch'
Sequential = nn.Sequential


def get_catalog_modules() -> Dict[str, str]:
    return PYTORCH_CATALOG_MODULES


def is_tensor(obj: Any) -> bool:
    return isinstance(obj, torch.Tensor)


def is_module(obj: Any) -> bool:
    return isinstance(obj, nn.Module)


def to_tensor(data: Any) -> torch.Tensor:
    if isinstance(data, torch.Tensor):
        return data
    if isinstance(data, np.ndarray):
        return torch.from_numpy(data)
    if isinstance(data, Sequence) and not isinstance(data, str):
        return torch.tensor(data)
    if isinstance(data, int):
        return torch.LongTensor([data])
    if isinstance(data, float):
        return torch.FloatTensor([data])
    raise TypeError(f'type {type(data)} cannot be converted to tensor.')


def to_pipeline_tensor(data: Any) -> torch.Tensor:
    return to_tensor(data)


def to_numpy(data: Any) -> np.ndarray:
    if isinstance(data, torch.Tensor):
        return data.detach().cpu().numpy()
    if isinstance(data, np.ndarray):
        return data
    return np.asarray(data)


def to_cpu(data: Any) -> Any:
    if isinstance(data, torch.Tensor) or hasattr(data, 'to'):
        return data.to('cpu')
    return data


def resolve_basic_layer_class(layer_type: str) -> Optional[Type]:
    if not isinstance(layer_type, str) or not layer_type:
        return None
    from mmcv.cnn import bricks as mmcv_bricks

    if hasattr(mmcv_bricks, layer_type):
        layer_cls = getattr(mmcv_bricks, layer_type)
        if isinstance(layer_cls, type) and issubclass(layer_cls, nn.Module):
            return layer_cls

    if hasattr(nn, layer_type):
        layer_cls = getattr(nn, layer_type)
        if isinstance(layer_cls, type) and issubclass(layer_cls, nn.Module):
            return layer_cls

    return None


def tensor_to_float(value: Any) -> float:
    if isinstance(value, torch.Tensor):
        return float(value.detach().cpu())
    return float(value)


def make_sampler_generator(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(int(seed))


def randperm(n: int, seed: Optional[int] = None, *,
             generator: Optional[torch.Generator] = None) -> List[int]:
    if seed is not None:
        generator = make_sampler_generator(seed)
    return torch.randperm(n, generator=generator).tolist()


def no_grad():
    return torch.no_grad()


def inference_mode():
    return torch.inference_mode()


def to_device(model: Any, device: str):
    return model.to(device)


def resolve_device(requested_device: str, distributed: bool) -> str:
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


def set_seed(seed: Optional[int], deterministic: bool, logger=None) -> None:
    if seed is None:
        if logger is not None:
            logger.info('No randomness.seed configured; RNG state is left unchanged.')
    else:
        seed = int(seed)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if logger is not None:
            logger.info(f'Random seed set to {seed}')

    torch.backends.cudnn.deterministic = bool(deterministic)
    if deterministic and logger is not None:
        logger.info('CUDNN deterministic mode enabled.')


def set_worker_seed(seed: int) -> None:
    torch.manual_seed(int(seed))


def setup_runtime_environment(env_cfg: Dict[str, Any], distributed: bool) -> None:
    from mmengine.utils.dl_utils import set_multi_processing

    mp_cfg = env_cfg.get('mp_cfg', {})
    if not isinstance(mp_cfg, dict):
        raise TypeError(f'env_cfg.mp_cfg must be a dict, but got {type(mp_cfg)}')

    set_multi_processing(
        mp_start_method=mp_cfg.get('mp_start_method', 'fork'),
        opencv_num_threads=int(mp_cfg.get('opencv_num_threads', 0)),
        distributed=distributed)
    torch.backends.cudnn.benchmark = bool(env_cfg.get('cudnn_benchmark', False))


def default_collate(batch: List[Dict]) -> Dict:
    from mmengine.structures import BaseDataElement

    collated_batch = {}
    elem = batch[0]
    for key in elem:
        values = [d[key] for d in batch]
        if isinstance(values[0], torch.Tensor):
            if all(v.shape == values[0].shape for v in values):
                collated_batch[key] = torch.stack(values, 0)
            elif values[0].dim() == 3:
                channels = values[0].shape[0]
                if all(v.dim() == 3 and v.shape[0] == channels for v in values):
                    max_h = max(v.shape[1] for v in values)
                    max_w = max(v.shape[2] for v in values)
                    padded = [
                        F.pad(v, (0, max_w - v.shape[2], 0, max_h - v.shape[1]))
                        for v in values
                    ]
                    collated_batch[key] = torch.stack(padded, 0)
                else:
                    shapes = [tuple(v.shape) for v in values]
                    raise ValueError(
                        f'Cannot collate tensor field "{key}" with '
                        f'incompatible channels/shapes: {shapes}. '
                        'Please provide a custom collate_fn.')
            else:
                shapes = [tuple(v.shape) for v in values]
                raise ValueError(
                    f'Cannot collate tensor field "{key}" with '
                    f'inconsistent shapes: {shapes}. '
                    'Please provide a custom collate_fn.')
        elif isinstance(values[0], BaseDataElement):
            collated_batch[key] = values
        elif isinstance(values[0], (int, float, str)):
            collated_batch[key] = values
        else:
            collated_batch[key] = values
    return collated_batch


def build_dataloader(dataset,
                     batch_size,
                     num_workers,
                     shuffle=True,
                     sampler=None,
                     batch_sampler=None,
                     collate_fn=None,
                     **kwargs):
    if num_workers == 0 and 'timeout' in kwargs and kwargs.get('timeout', 0) != 0:
        raise ValueError(
            'Invalid dataloader config: num_workers=0 requires timeout=0, '
            f'but got timeout={kwargs.get("timeout")}')

    if collate_fn is None:
        collate_fn = default_collate

    dataloader_kwargs = dict(
        dataset=dataset,
        num_workers=num_workers,
        collate_fn=collate_fn,
        **kwargs)

    if batch_sampler is not None:
        dataloader_kwargs['batch_sampler'] = batch_sampler
    else:
        dataloader_kwargs['batch_size'] = batch_size
        if sampler is not None:
            dataloader_kwargs['sampler'] = sampler
        else:
            dataloader_kwargs['shuffle'] = shuffle

    return DataLoader(**dataloader_kwargs)


def build_optim_wrapper(model, optim_wrapper_cfg: Dict[str, Any], logger=None):
    from mmengine.optim import build_optim_wrapper as mmengine_build_optim_wrapper

    optim_wrapper = mmengine_build_optim_wrapper(model, optim_wrapper_cfg)
    if logger is not None:
        logger.info(f'Using {type(optim_wrapper).__name__} for training')
    return optim_wrapper


def save_checkpoint(model,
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
    from mmengine.runner.checkpoint import (
        get_state_dict, save_checkpoint as save_mmengine_checkpoint)

    checkpoint = {
        'state_dict': get_state_dict(model),
        'optim_wrapper':
        optim_wrapper.state_dict() if save_optimizer and optim_wrapper is not None else None,
        'optimizer':
        optim_wrapper.optimizer.state_dict() if save_optimizer and optim_wrapper is not None else None,
        'epoch': epoch,
        'iter': iter_num,
        'scheduler':
        scheduler_state_dict(param_schedulers) if save_param_scheduler else None,
        'meta': meta,
        'message_hub': message_hub.state_dict(),
    }
    if before_save_callback is not None:
        before_save_callback(checkpoint)
    save_mmengine_checkpoint(
        checkpoint,
        file_path,
        file_client_args=file_client_args,
        backend_args=backend_args)


def load_checkpoint(model,
                    filename: str,
                    map_location: str = 'cpu',
                    strict: bool = False,
                    logger=None):
    from mmengine.runner import load_checkpoint as load_mmengine_checkpoint

    return load_mmengine_checkpoint(
        model,
        filename,
        map_location=map_location,
        strict=strict,
        logger=logger)


def init_distributed(env_cfg: Dict[str, Any], launcher: str) -> bool:
    if launcher == 'none':
        return False

    if not torch.cuda.is_available():
        raise RuntimeError(
            'Distributed training requires CUDA, but CUDA is not available.')

    dist_cfg = env_cfg.get('dist_cfg', {})
    if not isinstance(dist_cfg, dict):
        raise TypeError(
            f'env_cfg.dist_cfg must be a dict, but got {type(dist_cfg)}')

    from mmengine.dist import init_dist

    backend_name = dist_cfg.get('backend', 'nccl')
    timeout = dist_cfg.get('timeout')
    init_kwargs = dict(backend=backend_name)
    if timeout is not None:
        init_kwargs['timeout'] = timeout

    init_dist(launcher=launcher, **init_kwargs)
    return True


def get_dist_info():
    from mmengine.dist import get_dist_info as mmengine_get_dist_info
    return mmengine_get_dist_info()


def get_rank() -> int:
    return get_dist_info()[0]


def get_world_size() -> int:
    return get_dist_info()[1]


def is_main_process() -> bool:
    return get_rank() == 0


def barrier(distributed: bool = True) -> None:
    if distributed and torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.barrier()


def sync_string_from_rank0(value: str, distributed: bool) -> str:
    if not distributed:
        return value
    objects = [value if get_rank() == 0 else None]
    torch.distributed.broadcast_object_list(objects, src=0)
    return objects[0]


def broadcast_object_list(data: List[Any], src: int = 0) -> None:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.broadcast_object_list(data, src=src)


def collect_results(results: list, size: int, device: str = 'cpu', tmpdir=None):
    from mmengine.dist import collect_results as mmengine_collect_results
    return mmengine_collect_results(results, size, device=device, tmpdir=tmpdir)


def wrap_model_for_distributed_training(model, cfg):
    from mmengine.model import MMDistributedDataParallel

    find_unused_parameters = bool(cfg.get('find_unused_parameters', False))
    local_rank = int(os.environ['LOCAL_RANK'])
    return MMDistributedDataParallel(
        model,
        device_ids=[local_rank],
        broadcast_buffers=False,
        find_unused_parameters=find_unused_parameters)


def destroy_process_group() -> None:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


def should_skip_init_weights(resume_from: Optional[str],
                             load_from: Optional[str],
                             load_strict: bool) -> bool:
    return resume_from is not None


def resume_train_iterator(train_iterator, skip_batches: int) -> None:
    return None


def register_hook_helpers() -> None:
    from mmengine.model import (ExponentialMovingAverage, MomentumAnnealingEMA,
                                StochasticWeightAverage)
    from mmengine.registry import MODELS
    from models.layers import ExpMomentumEMA

    for cls in (StochasticWeightAverage, ExponentialMovingAverage,
                MomentumAnnealingEMA, ExpMomentumEMA):
        if MODELS.get(cls.__name__) is None:
            MODELS.register_module(module=cls)
