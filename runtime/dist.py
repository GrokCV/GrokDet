"""Distributed and device setup for the lightweight runtime."""

import backends

from .common import to_plain_dict


def init_distributed_runtime(cfg, launcher: str) -> bool:
    env_cfg = to_plain_dict(cfg.get('env_cfg', {}))
    if not isinstance(env_cfg, dict):
        raise TypeError(f'env_cfg must be a dict, but got {type(env_cfg)}')
    return backends.init_distributed(env_cfg, launcher)


def resolve_device(requested_device: str, distributed: bool) -> str:
    return backends.resolve_device(requested_device, distributed)


def sync_string_from_rank0(value: str, distributed: bool) -> str:
    """Broadcast a rank-0 string to every process."""
    return backends.sync_string_from_rank0(value, distributed)


def barrier(distributed: bool) -> None:
    backends.barrier(distributed)


def wrap_model_for_distributed_training(model, cfg):
    return backends.wrap_model_for_distributed_training(model, cfg)
