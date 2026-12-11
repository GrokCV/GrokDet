"""Shared helpers for the lightweight runtime."""

from typing import Any, Dict

import backends


def to_plain_dict(obj: Any) -> Any:
    """Recursively convert Config/ConfigDict/list into plain Python objects."""
    if isinstance(obj, dict):
        return {k: to_plain_dict(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [to_plain_dict(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(to_plain_dict(v) for v in obj)
    return obj


def init_runtime_environment(cfg, launcher: str) -> bool:
    env_cfg = to_plain_dict(cfg.get('env_cfg', {}))
    if not isinstance(env_cfg, dict):
        raise TypeError(f'env_cfg must be a dict, but got {type(env_cfg)}')
    backends.setup_runtime_environment(env_cfg, launcher != 'none')
    return backends.init_distributed(env_cfg, launcher)


def setup_randomness(cfg, logger) -> None:
    randomness = to_plain_dict(cfg.get('randomness', {}))
    if not isinstance(randomness, dict):
        raise TypeError(
            f'randomness must be a dict, but got {type(randomness)}')

    seed = randomness.get('seed', None)
    deterministic = bool(randomness.get('deterministic', False))
    backends.set_seed(seed, deterministic, logger=logger)


def tensor_to_float(value: Any) -> float:
    return backends.tensor_to_float(value)


def configure_default_non_blocking(model, cfg) -> None:
    """Enable async host-to-device transfer on CUDA unless explicitly disabled."""
    device = str(cfg.get('device', ''))
    if not device.startswith('cuda'):
        return
    model_cfg = cfg.get('model', None)
    dp_cfg = model_cfg.get('data_preprocessor', None) if isinstance(model_cfg, dict) else None
    if isinstance(dp_cfg, dict) and 'non_blocking' in dp_cfg:
        return
    backends.configure_data_preprocessor(model, non_blocking=True)


def resolve_dataset_meta(dataset, dataloader) -> Any:
    """Resolve dataset metainfo only from the explicit dataset object."""
    for ds in (dataset, getattr(dataloader, 'dataset', None)):
        if ds is not None and hasattr(ds, 'metainfo'):
            meta = ds.metainfo
            if meta is not None:
                return meta
    return None


def require_dataset_meta(dataset, dataloader, owner: str) -> Any:
    meta = resolve_dataset_meta(dataset, dataloader)
    if meta is None:
        raise RuntimeError(f'{owner} must expose non-empty dataset metainfo.')
    return meta


def get_configured_metric(metrics: Dict[str, Any], metric_key: str) -> float:
    if metric_key not in metrics:
        available = ', '.join(str(key) for key in metrics.keys())
        raise KeyError(
            f'Configured validation metric "{metric_key}" was not produced. '
            f'Available metrics: {available}')
    return float(metrics[metric_key])
