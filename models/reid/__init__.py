# Copyright (c) OpenMMLab. All rights reserved.
from .base_reid import BaseReID
from .fc_module import FcModule
from .gap import GlobalAveragePooling
from .linear_reid_head import LinearReIDHead

__all__ = ['BaseReID', 'GlobalAveragePooling', 'LinearReIDHead', 'FcModule']


def build_reid(cfg):
    """Build a ReID model from the package's explicit exports."""
    if not isinstance(cfg, dict):
        raise TypeError(f'ReID config must be a dict, but got {type(cfg)}')
    cfg = cfg.copy()
    obj_type = cfg.pop('type', None)
    if isinstance(obj_type, str):
        obj_type = obj_type.split('.')[-1]
        catalog = {name: globals()[name] for name in __all__}
        if obj_type not in catalog:
            raise KeyError(
                f'Unsupported ReID type: {obj_type}. '
                f'Supported types: {sorted(catalog)}')
        cls = catalog[obj_type]
    elif isinstance(obj_type, type):
        cls = obj_type
    else:
        raise TypeError('ReID config must contain a string or class "type"')
    return cls(**cfg)
