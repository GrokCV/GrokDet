# Copyright (c) OpenMMLab. All rights reserved.
from .base import BaseMOTModel
from .bytetrack import ByteTrack
from .deep_sort import DeepSORT
from .ocsort import OCSORT
from .qdtrack import QDTrack
from .strongsort import StrongSORT

__all__ = [
    'BaseMOTModel', 'ByteTrack', 'QDTrack', 'DeepSORT', 'StrongSORT', 'OCSORT'
]


def build_mot_model(cfg):
    """Build an MOT model from the package's explicit exports."""
    if not isinstance(cfg, dict):
        raise TypeError(f'MOT config must be a dict, but got {type(cfg)}')
    cfg = cfg.copy()
    obj_type = cfg.pop('type', None)
    if isinstance(obj_type, str):
        obj_type = obj_type.split('.')[-1]
        catalog = {name: globals()[name] for name in __all__}
        if obj_type not in catalog:
            raise KeyError(
                f'Unsupported MOT type: {obj_type}. '
                f'Supported types: {sorted(catalog)}')
        cls = catalog[obj_type]
    elif isinstance(obj_type, type):
        cls = obj_type
    else:
        raise TypeError('MOT config must contain a string or class "type"')
    return cls(**cfg)
