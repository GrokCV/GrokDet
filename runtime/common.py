"""Shared helpers for the lightweight runtime."""

from typing import Any, Dict

import torch


def to_plain_dict(obj: Any) -> Any:
    """Recursively convert Config/ConfigDict/list into plain Python objects."""
    if isinstance(obj, dict):
        return {k: to_plain_dict(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [to_plain_dict(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(to_plain_dict(v) for v in obj)
    return obj


def tensor_to_float(value: Any) -> float:
    if isinstance(value, torch.Tensor):
        return float(value.detach().cpu())
    return float(value)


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
