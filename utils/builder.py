import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any, List, Type, Optional, Sequence as TypingSequence
from torch.utils.data import DataLoader, Dataset, Sampler

from utils.explicit_catalogs import get_explicit_catalog
from mmengine.structures import BaseDataElement


class ClassResolutionError(ImportError):
    """Raised when a config type cannot be resolved from search paths."""


class ClassInitializationError(RuntimeError):
    """Raised when a resolved class fails to initialize."""


class CatalogSymbolNotFoundError(ImportError):
    """Raised when a symbol is absent from an already-loaded explicit catalog."""


def get_module_class(module_path: str, class_name: str) -> Type:
    """Get class from an explicit static catalog.
    
    Args:
        module_path (str): Logical package key
        class_name (str): Name of the symbol
        
    Returns:
        Type: The class object
    """
    explicit_catalog = get_explicit_catalog(module_path)
    if class_name in explicit_catalog:
        return explicit_catalog[class_name]

    supported = ', '.join(sorted(explicit_catalog.keys()))
    raise CatalogSymbolNotFoundError(
        f'Failed to import {class_name} from {module_path}. '
        f'It is not present in the explicit catalog. Supported symbols: '
        f'{supported}')


def _resolve_basic_layer_class(layer_type: str) -> Optional[Type[nn.Module]]:
    """Resolve basic nn/mmcv layer class by type name."""
    if not isinstance(layer_type, str) or not layer_type:
        return None

    # Prefer mmcv wrappers first (e.g. Linear handles empty tensor edge cases).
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


def build_basic_layer(cfg: Dict) -> nn.Module:
    """Build basic nn/mmcv layer modules such as Linear/Conv/Norm/Activation."""
    if isinstance(cfg, nn.Module):
        return cfg
    if not isinstance(cfg, dict):
        raise TypeError(f'cfg must be a dict or nn.Module, but got {type(cfg)}')

    cfg_ = cfg.copy()
    layer_type = cfg_.pop('type', None)
    if not isinstance(layer_type, str):
        raise TypeError(
            f'cfg["type"] for basic layer must be a str, but got {type(layer_type)}')

    layer_cls = _resolve_basic_layer_class(layer_type)
    if layer_cls is None:
        raise ImportError(f'Unsupported basic layer type: {layer_type}')

    try:
        return layer_cls(**cfg_)
    except Exception as e:
        raise ClassInitializationError(
            f'Found basic layer type "{layer_type}" but failed to initialize it: {e}')


def build_from_config(
    cfg: Dict,
    search_paths: TypingSequence[str],
    default_args: Optional[Dict[str, Any]] = None) -> Any:
    """Build an object from config with explicit module search paths.

    Args:
        cfg (dict): Config dict that contains key ``type``.
        search_paths (list[str]): Module paths used to resolve ``type``.

    Returns:
        Any: The built object.
    """
    if isinstance(cfg, nn.Module):
        return cfg

    if not isinstance(cfg, dict):
        raise TypeError(f'cfg must be a dict or nn.Module, but got {type(cfg)}')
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
            except CatalogSymbolNotFoundError as e:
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


def build_backbone(cfg: Dict) -> nn.Module:
    """Build backbone network.
    
    Args:
        cfg (dict): Backbone configuration
        
    Returns:
        nn.Module: Backbone module
    """
    if not isinstance(cfg, dict):
        raise TypeError(f'cfg must be a dict, but got {type(cfg)}')
    
    return build_from_config(cfg, ['models.backbones'])


def build_neck(cfg: Dict) -> nn.Module:
    """Build feature fusion network.
    
    Args:
        cfg (dict): Neck configuration
        
    Returns:
        nn.Module: Neck module
    """
    if isinstance(cfg, list):
        if len(cfg) == 0:
            raise ValueError('cfg list for neck must not be empty')
        return nn.Sequential(*[build_neck(neck_cfg) for neck_cfg in cfg])

    if not isinstance(cfg, dict):
        raise TypeError(f'cfg must be a dict or list, but got {type(cfg)}')

    return build_from_config(cfg, ['models.necks'])


def build_conv(cfg: Dict) -> nn.Module:
    """Build convolution-like interaction module.

    Args:
        cfg (dict): Module configuration

    Returns:
        nn.Module: Built module
    """
    if not isinstance(cfg, dict):
        raise TypeError(f'cfg must be a dict, but got {type(cfg)}')

    module_candidates = [
        'models.layers',
        'models.layers.transformer',
    ]
    return build_from_config(cfg, module_candidates)


def build_layer(cfg: Dict) -> nn.Module:
    """Build layer components.
    
    Args:
        cfg (dict): Layer configuration
        
    Returns:
        nn.Module: Layer module
    """
    if not isinstance(cfg, dict):
        raise TypeError(f'cfg must be a dict, but got {type(cfg)}')
    
    return build_from_config(cfg, ['models.layers'])


def build_loss(cfg: Dict) -> nn.Module:
    """Build loss function.
    
    Args:
        cfg (dict): Loss configuration
        
    Returns:
        nn.Module: Loss module
    """
    if not isinstance(cfg, dict):
        raise TypeError(f'cfg must be a dict, but got {type(cfg)}')
    
    return build_from_config(cfg, ['models.losses'])


def build_head(cfg: Dict) -> nn.Module:
    """Build detection head.
    
    Args:
        cfg (dict): Head configuration
        
    Returns:
        nn.Module: Head module
    """
    if not isinstance(cfg, dict):
        raise TypeError(f'cfg must be a dict, but got {type(cfg)}')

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
        'models.roi_heads.shared_heads'
    ]

    return build_from_config(cfg, head_search_paths)


TOP_LEVEL_MODEL_PATHS = (
    'models.detectors',
    'models.mot',
    'models.vis',
    'models.reid',
)


def build_model(cfg: Dict) -> nn.Module:
    """Build a top-level detector, MOT, VIS, or ReID model."""
    if isinstance(cfg, nn.Module):
        return cfg
    if not isinstance(cfg, dict):
        raise TypeError(
            f'cfg must be a dict or nn.Module, but got {type(cfg)}')

    return build_from_config(cfg, TOP_LEVEL_MODEL_PATHS)


def build_detector(cfg: Dict) -> nn.Module:
    """Build detector.
    
    Args:
        cfg (dict): Detector configuration
        
    Returns:
        nn.Module: Detector module
    """
    if not isinstance(cfg, dict):
        raise TypeError(f'cfg must be a dict, but got {type(cfg)}')
    
    # 直接实例化 detector，让 detector 内部自己调用 build_*。
    return build_from_config(cfg, ['models.detectors'])


def build_tracker(cfg: Dict) -> nn.Module:
    """Build tracker.

    Args:
        cfg (dict): Tracker configuration

    Returns:
        nn.Module: Tracker module
    """
    if not isinstance(cfg, dict):
        raise TypeError(f'cfg must be a dict, but got {type(cfg)}')

    return build_from_config(cfg, ['models.trackers'])


def build_tracking_head(cfg: Dict) -> nn.Module:
    """Build a trainable tracking head."""
    if not isinstance(cfg, dict):
        raise TypeError(f'cfg must be a dict, but got {type(cfg)}')

    return build_from_config(cfg, ['models.tracking_heads'])


def build_reid(cfg: Dict) -> nn.Module:
    """Build a ReID model."""
    if isinstance(cfg, nn.Module):
        return cfg
    if not isinstance(cfg, dict):
        raise TypeError(
            f'cfg must be a dict or nn.Module, but got {type(cfg)}')

    return build_from_config(cfg, ['models.reid'])


def build_reid_neck(cfg: Dict) -> nn.Module:
    """Build a ReID-specific feature neck."""
    if isinstance(cfg, nn.Module):
        return cfg
    if not isinstance(cfg, dict):
        raise TypeError(
            f'cfg must be a dict or nn.Module, but got {type(cfg)}')
    return build_from_config(cfg, ['models.reid'])


def build_reid_head(cfg: Dict) -> nn.Module:
    """Build a ReID-specific embedding head."""
    if isinstance(cfg, nn.Module):
        return cfg
    if not isinstance(cfg, dict):
        raise TypeError(
            f'cfg must be a dict or nn.Module, but got {type(cfg)}')
    return build_from_config(cfg, ['models.reid'])


def build_pipeline(pipeline_cfg: List[Dict]) -> List:
    """Build data processing pipeline.
    
    Args:
        pipeline_cfg (list[dict]): Pipeline configuration list
        
    Returns:
        list: List of transform objects
    """
    pipeline = []
    for transform_cfg in pipeline_cfg:
        if not isinstance(transform_cfg, dict):
            raise TypeError(f'pipeline config must be a dict, but got {type(transform_cfg)}')

        module_candidates = [
            'datasets.transforms',
            'mmcv.transforms',
        ]
        pipeline.append(build_from_config(transform_cfg, module_candidates))

    return pipeline


def build_dataset(cfg: Dict) -> Any:
    """Build dataset.

    Args:
        cfg (dict): Dataset configuration

    Returns:
        Dataset: The built dataset object
    """
    if not isinstance(cfg, dict):
        raise TypeError(f'cfg must be a dict, but got {type(cfg)}')

    cfg = cfg.copy()
    dataset_type = cfg.pop('type')

    # Build data processing pipeline if it exists
    if 'pipeline' in cfg:
        # 复用 build_pipeline 函数
        cfg['pipeline'] = build_pipeline(cfg['pipeline'])
    cfg['type'] = dataset_type
    return build_from_config(cfg, ['datasets'])


def build_sampler(cfg: Optional[Dict], dataset) -> Optional[Sampler]:
    """Build dataloader sampler from config."""
    if cfg is None:
        return None
    if isinstance(cfg, Sampler):
        return cfg
    if not isinstance(cfg, dict):
        raise TypeError(f'sampler cfg must be a dict or Sampler, but got {type(cfg)}')

    sampler = build_from_config(
        cfg,
        ['mmengine.dataset', 'datasets.samplers'],
        default_args=dict(dataset=dataset))

    return sampler


def build_batch_sampler(cfg: Optional[Dict],
                        sampler: Optional[Sampler],
                        batch_size: int,
                        drop_last: bool = False):
    """Build dataloader batch sampler from config."""
    if cfg is None:
        return None
    if sampler is None:
        raise ValueError('batch_sampler requires a base sampler, but got None')
    if not isinstance(cfg, dict):
        raise TypeError(
            f'batch_sampler cfg must be a dict, but got {type(cfg)}')

    return build_from_config(
        cfg,
        ['datasets.samplers'],
        default_args=dict(
            sampler=sampler, batch_size=batch_size, drop_last=drop_last))


def default_collate(batch: List[Dict]) -> Dict:
    """一个能够处理DetDataSample的自定义collate函数。

    它将批次中的数据字典列表转换为一个单一的字典，
    其中张量被堆叠，而DetDataSample和其他类型被收集到列表中。
    """
    collated_batch = {}
    # 获取第一个样本的所有键
    elem = batch[0]
    for key in elem:
        # 提取当前键在整个批次中的所有值
        values = [d[key] for d in batch]
        # 获取第一个值的类型
        elem_type = type(values[0])

        if isinstance(values[0], torch.Tensor):
            # 张量默认直接堆叠；3D 图像张量支持右下补零后再堆叠。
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
            # 如果是我们的自定义数据元素，则直接收集为列表
            collated_batch[key] = values
        elif isinstance(values[0], (int, float, str)):
            # 对基本类型也收集为列表
            collated_batch[key] = values
        else:
            # 对于其他类型，如numpy数组或字典，可以根据需要添加处理逻辑
            # 这里我们简单地将它们收集到列表中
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
    """构建数据加载器
    
    Args:
        dataset (Dataset): Dataset instance
        batch_size (int): Batch size
        num_workers (int): Number of workers
        shuffle (bool): Whether to shuffle data
        sampler (Sampler, optional): Base sampler
        batch_sampler (Sampler, optional): Batch sampler
        collate_fn (callable): Custom collate function
        **kwargs: Additional keyword arguments for DataLoader
        
    Returns:
        DataLoader: PyTorch数据加载器
    """
    
    # DataLoader 约束：当 num_workers=0 时 timeout 必须为 0。
    if num_workers == 0 and 'timeout' in kwargs and kwargs.get('timeout', 0) != 0:
        raise ValueError(
            "Invalid dataloader config: num_workers=0 requires timeout=0, "
            f"but got timeout={kwargs.get('timeout')}")

    # 关键修复：总是使用我们自定义的collate_fn，除非用户明确提供了其他的。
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

    data_loader = DataLoader(**dataloader_kwargs)
    return data_loader


def build_evaluator(cfg):
    """Build evaluator from config.
    
    Args:
        cfg (dict): Config dict for evaluation.
            It should contain:
            - type (str): Evaluator type, e.g., 'CocoMetric', 'VOCMetric'
            - Other parameters specific to each evaluator
    
    Returns:
        object: Built evaluator.
    """
    if not isinstance(cfg, dict):
        raise TypeError(f'cfg must be a dict, but got {type(cfg)}')

    cfg = cfg.copy()
    cfg.pop('interval', None)  # 运行频率由训练循环控制，不属于 evaluator 构造参数

    # MultiDatasetsEvaluator 等会把子 metric 放在 `metrics` 字段里，
    # 这里递归提前实例化，避免依赖 MMEngine registry。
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


def build_taskutils(cfg: Dict, default_args: Optional[Dict] = None) -> Any:
    """Build task module utility.

    Args:
        cfg (dict): Task util configuration. It must contain a 'type' key.
        default_args (dict, optional): Default kwargs that will be used when
            keys are missing in cfg. This keeps compatibility with
            MMEngine-style ``build_from_cfg`` call sites.

    Returns:
        Any: The built task util module instance.
    """
    if not isinstance(cfg, dict):
        raise TypeError(f'cfg must be a dict, but got {type(cfg)}')

    module_candidates = [
        'models.task_modules.prior_generators',
        'models.task_modules.coders',
        'models.task_modules.assigners',
        'models.task_modules.samplers',
        'models.task_modules.tracking'
    ]
    return build_from_config(cfg, module_candidates, default_args=default_args)


def build_transform(cfg: Dict) -> Any:
    """Build a single data transform from a config dict.

    Args:
        cfg (dict): Transform configuration

    Returns:
        object: The built transform object
    """
    if not isinstance(cfg, dict):
        raise TypeError(f'Transform config must be a dict, but got {type(cfg)}')

    module_candidates = [
        'datasets.transforms',
        'mmcv.transforms',
    ]
    return build_from_config(cfg, module_candidates)


def build_plugin(cfg: Dict) -> nn.Module:
    """Build plugin module (e.g. GeneralizedAttention, NonLocal, etc.).

    Args:
        cfg (dict): Plugin configuration

    Returns:
        nn.Module: Plugin module
    """
    if not isinstance(cfg, dict):
        raise TypeError(f'cfg must be a dict, but got {type(cfg)}')

    cfg = cfg.copy()
    plugin_type = cfg.pop('type')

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
        except CatalogSymbolNotFoundError as e:
            last_error = e

    raise ImportError(
        f'Failed to import plugin "{plugin_type}" from candidates '
        f'{module_candidates}. Last error: {last_error}')

def build_language_model(cfg: Dict) -> nn.Module:
    """Build language model.

    Args:
        cfg (dict): Language model configuration

    Returns:
        nn.Module: Language model module
    """
    if not isinstance(cfg, dict):
        raise TypeError(f'cfg must be a dict, but got {type(cfg)}')

    return build_from_config(cfg, ['models.language_models'])
