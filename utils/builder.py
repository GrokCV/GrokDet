from typing import Any, Dict, List, Optional, Sequence as TypingSequence, Type

import backends
from utils.explicit_catalogs import get_explicit_catalog


class ClassResolutionError(ImportError):
    """Raised when a config type cannot be resolved from search paths."""


class ClassInitializationError(RuntimeError):
    """Raised when a resolved class fails to initialize."""


class CatalogSymbolNotFoundError(ImportError):
    """Raised when a symbol is absent from an already-loaded explicit catalog."""


def get_module_class(module_path: str, class_name: str) -> Type:
    """Get class from an explicit static catalog."""
    explicit_catalog = get_explicit_catalog(module_path)
    if class_name in explicit_catalog:
        return explicit_catalog[class_name]

    supported = ', '.join(sorted(explicit_catalog.keys()))
    raise CatalogSymbolNotFoundError(
        f'Failed to import {class_name} from {module_path}. '
        f'It is not present in the explicit catalog. Supported symbols: '
        f'{supported}')


def _resolve_basic_layer_class(layer_type: str) -> Optional[Type]:
    """Resolve basic nn / ConvModule / Scale layer class by type name."""
    if not isinstance(layer_type, str) or not layer_type:
        return None

    if backends.NAME == 'jittor':
        import jittor.nn as jnn
        import models_jt.layers as jt_layers

        if hasattr(jt_layers, layer_type):
            layer_cls = getattr(jt_layers, layer_type)
            if isinstance(layer_cls, type) and issubclass(layer_cls, jnn.Module):
                return layer_cls

        if hasattr(jnn, layer_type):
            layer_cls = getattr(jnn, layer_type)
            if isinstance(layer_cls, type) and issubclass(layer_cls, jnn.Module):
                return layer_cls

        return None

    import torch.nn as nn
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


def build_basic_layer(cfg: Any):
    """Build basic nn/mmcv layer modules such as Linear/Conv/Norm/Activation."""
    if backends.is_module(cfg):
        return cfg
    if not isinstance(cfg, dict):
        raise TypeError(f'cfg must be a dict or Module, but got {type(cfg)}')

    cfg_ = cfg.copy()
    layer_type = cfg_.pop('type', None)
    if isinstance(layer_type, type):
        return layer_type(**cfg_)
    if not isinstance(layer_type, str):
        raise TypeError(
            f'cfg["type"] for basic layer must be a str or class, but got {type(layer_type)}')

    layer_cls = _resolve_basic_layer_class(layer_type)
    if layer_cls is None:
        raise ImportError(f'Unsupported basic layer type: {layer_type}')

    try:
        return layer_cls(**cfg_)
    except Exception as e:
        raise ClassInitializationError(
            f'Found basic layer type "{layer_type}" but failed to initialize it: {e}')


def build_from_config(
    cfg: Any,
    search_paths: TypingSequence[str],
    default_args: Optional[Dict[str, Any]] = None) -> Any:
    """Build an object from config with explicit module search paths.

    Supports three forms:
    - An already-instantiated model/module object (returned as-is).
    - A config dict with ``type=<Class>`` (instantiated directly).
    - A config dict with ``type='<ClassName>'`` (resolved via static whitelist).
    """
    if backends.is_module(cfg):
        return cfg

    if not isinstance(cfg, dict):
        raise TypeError(f'cfg must be a dict or Module, but got {type(cfg)}')
    if not search_paths:
        raise ValueError('search_paths must not be empty')

    cfg_ = cfg.copy()
    if default_args:
        for k, v in default_args.items():
            cfg_.setdefault(k, v)
    obj_type = cfg_.pop('type', None)
    if obj_type is None:
        raise KeyError('cfg must contain key "type"')

    if isinstance(obj_type, str):
        resolve_errors: List[str] = []
        init_errors: List[str] = []
        for module_path in search_paths:
            try:
                obj_cls = get_module_class(module_path, obj_type)
            except (CatalogSymbolNotFoundError, KeyError) as e:
                resolve_errors.append(f'{module_path}: {e}')
            else:
                try:
                    return obj_cls(**cfg_)
                except Exception as e:
                    init_errors.append(
                        f'{module_path}.{getattr(obj_cls, "__name__", obj_type)}: {e}')

        if init_errors:
            raise ClassInitializationError(
                f'Found type "{obj_type}" but failed to initialize it. '
                f'Last errors: {init_errors[-3:]}')

        raise ClassResolutionError(
            f'Failed to resolve type "{obj_type}" from candidates {search_paths}. '
            f'Last errors: {resolve_errors[-3:]}')

    if isinstance(obj_type, type):
        return obj_type(**cfg_)

    raise TypeError(
        f'cfg["type"] must be a str or class, but got {type(obj_type)}')


def build_backbone(cfg: Any):
    """Build backbone network."""
    if backends.is_module(cfg):
        return cfg
    if not isinstance(cfg, dict):
        raise TypeError(f'cfg must be a dict or Module, but got {type(cfg)}')
    return build_from_config(cfg, ['models.backbones'])


def build_neck(cfg: Any):
    """Build feature fusion network."""
    if backends.is_module(cfg):
        return cfg
    if isinstance(cfg, list):
        if len(cfg) == 0:
            raise ValueError('cfg list for neck must not be empty')
        return backends.Sequential(*[build_neck(neck_cfg) for neck_cfg in cfg])
    if not isinstance(cfg, dict):
        raise TypeError(f'cfg must be a dict, list, or Module, but got {type(cfg)}')
    return build_from_config(cfg, ['models.necks'])


def build_conv(cfg: Any):
    """Build convolution-like interaction module."""
    if backends.is_module(cfg):
        return cfg
    if not isinstance(cfg, dict):
        raise TypeError(f'cfg must be a dict or Module, but got {type(cfg)}')
    return build_from_config(cfg, ['models.layers', 'models.layers.transformer'])


def build_layer(cfg: Any):
    """Build layer components."""
    if backends.is_module(cfg):
        return cfg
    if not isinstance(cfg, dict):
        raise TypeError(f'cfg must be a dict or Module, but got {type(cfg)}')
    return build_from_config(cfg, ['models.layers'])


def build_loss(cfg: Any):
    """Build loss function."""
    if backends.is_module(cfg):
        return cfg
    if not isinstance(cfg, dict):
        raise TypeError(f'cfg must be a dict or Module, but got {type(cfg)}')
    return build_from_config(cfg, ['models.losses'])


def build_head(cfg: Any):
    """Build detection head."""
    if backends.is_module(cfg):
        return cfg
    if not isinstance(cfg, dict):
        raise TypeError(f'cfg must be a dict or Module, but got {type(cfg)}')

    obj_type = cfg.get('type')
    if isinstance(obj_type, str) and _resolve_basic_layer_class(obj_type) is not None:
        return build_basic_layer(cfg)

    head_search_paths = [
        'models.dense_heads',
        'models.seg_heads',
        'models.seg_heads.panoptic_fusion_heads',
        'models.roi_heads',
        'models.roi_heads.bbox_heads',
        'models.roi_heads.mask_heads',
        'models.roi_heads.roi_extractors',
        'models.roi_heads.shared_heads',
    ]
    return build_from_config(cfg, head_search_paths)


TOP_LEVEL_MODEL_PATHS = (
    'models.detectors',
    'models.mot',
    'models.vis',
    'models.reid',
)


def build_model(cfg: Any):
    """Build a top-level detector, MOT, VIS, or ReID model."""
    if backends.is_module(cfg):
        return cfg
    if not isinstance(cfg, dict):
        raise TypeError(
            f'cfg must be a dict or Module, but got {type(cfg)}')
    return build_from_config(cfg, TOP_LEVEL_MODEL_PATHS)


def build_detector(cfg: Any):
    """Build detector."""
    if backends.is_module(cfg):
        return cfg
    if not isinstance(cfg, dict):
        raise TypeError(f'cfg must be a dict or Module, but got {type(cfg)}')
    return build_from_config(cfg, ['models.detectors'])


def build_tracker(cfg: Any):
    """Build tracker."""
    if backends.is_module(cfg):
        return cfg
    if not isinstance(cfg, dict):
        raise TypeError(f'cfg must be a dict or Module, but got {type(cfg)}')
    return build_from_config(cfg, ['models.trackers'])


def build_tracking_head(cfg: Any):
    """Build a trainable tracking head."""
    if backends.is_module(cfg):
        return cfg
    if not isinstance(cfg, dict):
        raise TypeError(f'cfg must be a dict or Module, but got {type(cfg)}')
    return build_from_config(cfg, ['models.tracking_heads'])


def build_reid(cfg: Any):
    """Build a ReID model."""
    if backends.is_module(cfg):
        return cfg
    if not isinstance(cfg, dict):
        raise TypeError(f'cfg must be a dict or Module, but got {type(cfg)}')
    return build_from_config(cfg, ['models.reid'])


def build_reid_neck(cfg: Any):
    """Build a ReID-specific feature neck."""
    if backends.is_module(cfg):
        return cfg
    if not isinstance(cfg, dict):
        raise TypeError(f'cfg must be a dict or Module, but got {type(cfg)}')
    return build_from_config(cfg, ['models.reid'])


def build_reid_head(cfg: Any):
    """Build a ReID-specific embedding head."""
    if backends.is_module(cfg):
        return cfg
    if not isinstance(cfg, dict):
        raise TypeError(f'cfg must be a dict or Module, but got {type(cfg)}')
    return build_from_config(cfg, ['models.reid'])


def build_pipeline(pipeline_cfg: List[Any]) -> List:
    """Build data processing pipeline."""
    pipeline = []
    for transform_cfg in pipeline_cfg:
        if callable(transform_cfg) and not isinstance(transform_cfg, type):
            pipeline.append(transform_cfg)
            continue
        if not isinstance(transform_cfg, dict):
            raise TypeError(
                f'pipeline config must be a dict or callable, but got {type(transform_cfg)}')
        pipeline.append(
            build_from_config(transform_cfg, ['datasets.transforms', 'mmcv.transforms']))
    return pipeline


def build_dataset(cfg: Any) -> Any:
    """Build dataset."""
    if not isinstance(cfg, dict):
        if hasattr(cfg, '__len__') and hasattr(cfg, '__getitem__'):
            return cfg
        raise TypeError(f'cfg must be a dict or Dataset, but got {type(cfg)}')

    cfg = cfg.copy()
    dataset_type = cfg.pop('type')
    if 'pipeline' in cfg:
        cfg['pipeline'] = build_pipeline(cfg['pipeline'])
    cfg['type'] = dataset_type
    return build_from_config(cfg, ['datasets'])


def build_sampler(cfg: Optional[Any], dataset) -> Optional[Any]:
    """Build dataloader sampler from config."""
    if cfg is None:
        return None
    if isinstance(cfg, backends.SamplerBase):
        return cfg
    if not isinstance(cfg, dict):
        raise TypeError(
            f'sampler cfg must be a dict or Sampler, but got {type(cfg)}')
    return build_from_config(
        cfg,
        ['mmengine.dataset', 'datasets.samplers'],
        default_args=dict(dataset=dataset))


def build_batch_sampler(cfg: Optional[Any],
                        sampler: Optional[Any],
                        batch_size: int,
                        drop_last: bool = False):
    """Build dataloader batch sampler from config."""
    if cfg is None:
        return None
    if isinstance(cfg, backends.BatchSamplerBase):
        return cfg
    if sampler is None:
        raise ValueError('batch_sampler requires a base sampler, but got None')
    if not isinstance(cfg, dict):
        raise TypeError(
            f'batch_sampler cfg must be a dict or BatchSampler, but got {type(cfg)}')
    return build_from_config(
        cfg,
        ['datasets.samplers'],
        default_args=dict(
            sampler=sampler, batch_size=batch_size, drop_last=drop_last))


def default_collate(batch: List[Dict]) -> Dict:
    """Delegate default collation to the active backend."""
    return backends.default_collate(batch)


def build_dataloader(dataset,
                     batch_size,
                     num_workers,
                     shuffle=True,
                     sampler=None,
                     batch_sampler=None,
                     collate_fn=None,
                     **kwargs):
    """Build dataloader via the active backend."""
    return backends.build_dataloader(
        dataset=dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=shuffle,
        sampler=sampler,
        batch_sampler=batch_sampler,
        collate_fn=collate_fn,
        **kwargs)


def build_evaluator(cfg: Any):
    """Build evaluator from config or pass through instantiated evaluator."""
    if not isinstance(cfg, dict):
        if hasattr(cfg, 'process') and hasattr(cfg, 'evaluate'):
            return cfg
        raise TypeError(f'cfg must be a dict or Evaluator, but got {type(cfg)}')

    cfg = cfg.copy()
    cfg.pop('interval', None)

    if 'metrics' in cfg:
        metric_cfg = cfg['metrics']
        if isinstance(metric_cfg, dict) and 'type' in metric_cfg:
            cfg['metrics'] = build_evaluator(metric_cfg)
        elif isinstance(metric_cfg, dict):
            raise KeyError('evaluator.metrics dict must contain key "type"')
        elif isinstance(metric_cfg, list):
            built_metrics = []
            for item in metric_cfg:
                if isinstance(item, dict) and 'type' in item:
                    built_metrics.append(build_evaluator(item))
                elif hasattr(item, 'process') and hasattr(item, 'evaluate'):
                    built_metrics.append(item)
                else:
                    raise TypeError(
                        'Each evaluator.metrics item must be a metric config '
                        'dict with key "type" or a metric instance with '
                        'process/evaluate methods.')
            cfg['metrics'] = built_metrics
        else:
            raise TypeError(
                'evaluator.metrics must be a dict or list, but got '
                f'{type(metric_cfg)}')

    try:
        return build_from_config(cfg, ['evaluation.metrics', 'evaluation.evaluator'])
    except ImportError as e:
        evaluator_type = cfg.get('type', '<missing type>')
        raise ImportError(
            f'Failed to build evaluator "{evaluator_type}" from '
            'evaluation.metrics/evaluation.evaluator. '
            f'Error: {e}')


def build_taskutils(cfg: Any, default_args: Optional[Dict] = None) -> Any:
    """Build task module utility."""
    if not isinstance(cfg, dict):
        if cfg is None or isinstance(
                cfg, (type, bool, int, float, complex, str, bytes, list, tuple,
                      set, frozenset)):
            raise TypeError(
                f'cfg must be a dict or task util instance, but got {type(cfg)}')
        return cfg

    module_candidates = [
        'models.task_modules.prior_generators',
        'models.task_modules.coders',
        'models.task_modules.assigners',
        'models.task_modules.samplers',
        'models.task_modules.tracking',
    ]
    return build_from_config(cfg, module_candidates, default_args=default_args)


def build_transform(cfg: Any) -> Any:
    """Build a single data transform from a config dict or callable."""
    if callable(cfg) and not isinstance(cfg, type):
        return cfg
    if not isinstance(cfg, dict):
        raise TypeError(f'Transform config must be a dict or callable, but got {type(cfg)}')
    return build_from_config(cfg, ['datasets.transforms', 'mmcv.transforms'])


def build_plugin(cfg: Any):
    """Build plugin module."""
    if backends.is_module(cfg):
        return cfg
    if not isinstance(cfg, dict):
        raise TypeError(f'cfg must be a dict or Module, but got {type(cfg)}')

    cfg = cfg.copy()
    plugin_type = cfg.pop('type')
    if isinstance(plugin_type, type):
        return plugin_type(**cfg)

    module_candidates = [
        'models.layers',
        'models.backbones',
        'mmcv.cnn',
    ]

    last_error = None
    for module_path in module_candidates:
        try:
            plugin_cls = get_module_class(module_path, plugin_type)
            return plugin_cls(**cfg)
        except (CatalogSymbolNotFoundError, KeyError) as e:
            last_error = e

    raise ImportError(
        f'Failed to import plugin "{plugin_type}" from candidates '
        f'{module_candidates}. Last error: {last_error}')


def build_language_model(cfg: Any):
    """Build language model."""
    if backends.is_module(cfg):
        return cfg
    if not isinstance(cfg, dict):
        raise TypeError(f'cfg must be a dict or Module, but got {type(cfg)}')
    return build_from_config(cfg, ['models.language_models'])
