"""Shared helpers for the lightweight runtime."""

from typing import Any, Dict, Optional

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


def extract_primary_map(metrics: Dict[str, Any]) -> Optional[float]:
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


def resolve_dataset_meta(dataset, dataloader) -> Any:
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
