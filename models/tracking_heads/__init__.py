# Copyright (c) OpenMMLab. All rights reserved.
from .mask2former_track_head import Mask2FormerTrackHead
from .quasi_dense_embed_head import QuasiDenseEmbedHead
from .quasi_dense_track_head import QuasiDenseTrackHead
from .roi_embed_head import RoIEmbedHead
from .roi_track_head import RoITrackHead

__all__ = [
    'QuasiDenseEmbedHead', 'QuasiDenseTrackHead', 'Mask2FormerTrackHead',
    'RoIEmbedHead', 'RoITrackHead'
]


def build_tracking_head(cfg):
    """Build a tracking head from the package's explicit exports."""
    if not isinstance(cfg, dict):
        raise TypeError(
            f'Tracking-head config must be a dict, but got {type(cfg)}')
    cfg = cfg.copy()
    obj_type = cfg.pop('type', None)
    if isinstance(obj_type, str):
        obj_type = obj_type.split('.')[-1]
        catalog = {name: globals()[name] for name in __all__}
        if obj_type not in catalog:
            raise KeyError(
                f'Unsupported tracking-head type: {obj_type}. '
                f'Supported types: {sorted(catalog)}')
        cls = catalog[obj_type]
    elif isinstance(obj_type, type):
        cls = obj_type
    else:
        raise TypeError(
            'Tracking-head config must contain a string or class "type"')
    return cls(**cfg)
