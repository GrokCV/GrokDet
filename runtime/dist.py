"""Distributed and device setup for the lightweight runtime."""

import os

import torch

from mmengine.dist import get_dist_info
from mmengine.dist import init_dist
from mmengine.model import MMDistributedDataParallel

from .common import to_plain_dict


def init_distributed_runtime(cfg, launcher: str) -> bool:
    if launcher == 'none':
        return False

    if not torch.cuda.is_available():
        raise RuntimeError(
            'Distributed training requires CUDA, but CUDA is not available.')

    env_cfg = to_plain_dict(cfg.get('env_cfg', {}))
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


def sync_string_from_rank0(value: str, distributed: bool) -> str:
    """Broadcast a rank-0 string to every process."""
    if not distributed:
        return value
    objects = [value if get_dist_info()[0] == 0 else None]
    torch.distributed.broadcast_object_list(objects, src=0)
    return objects[0]


def barrier(distributed: bool) -> None:
    if distributed:
        torch.distributed.barrier()


def wrap_model_for_distributed_training(model, cfg):
    find_unused_parameters = bool(cfg.get('find_unused_parameters', False))
    local_rank = int(os.environ['LOCAL_RANK'])
    return MMDistributedDataParallel(
        model,
        device_ids=[local_rank],
        broadcast_buffers=False,
        find_unused_parameters=find_unused_parameters)
