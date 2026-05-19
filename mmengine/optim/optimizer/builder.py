# Copyright (c) OpenMMLab. All rights reserved.
import copy
import inspect
from typing import Dict, Union

import torch
import torch.nn as nn

from mmengine.config import Config, ConfigDict
from mmengine.device import is_npu_available, is_npu_support_full_precision
from .base import BaseOptimWrapper
from utils.builder import get_module_class


_SUPPORTED_TORCH_OPTIMIZER_CLASSES = {
    'SGD': torch.optim.SGD,
    'Adam': torch.optim.Adam,
    'AdamW': torch.optim.AdamW,
}


def _resolve_explicit_class(package_key: str,
                            symbol_name: str,
                            expected_base=None):
    symbol = get_module_class(package_key, symbol_name)
    if expected_base is not None:
        if not inspect.isclass(symbol) or not issubclass(symbol, expected_base):
            raise TypeError(
                f'Resolved symbol "{symbol_name}" from "{package_key}" must '
                f'inherit {expected_base}, but got {symbol}')
    return symbol


def _resolve_wrapper_class(wrapper_type):
    if inspect.isclass(wrapper_type):
        if not issubclass(wrapper_type, BaseOptimWrapper):
            raise TypeError(
                f'Optimizer wrapper class must inherit BaseOptimWrapper, '
                f'but got {wrapper_type}')
        return wrapper_type
    if not isinstance(wrapper_type, str):
        raise TypeError(
            'Optimizer wrapper type must be a class or explicitly exported '
            'string, '
            f'but got {type(wrapper_type)}')
    return _resolve_explicit_class('mmengine.optim.optimizer', wrapper_type,
                                   BaseOptimWrapper)


def _resolve_constructor_class(constructor_type):
    if inspect.isclass(constructor_type):
        return constructor_type
    if not isinstance(constructor_type, str):
        raise TypeError(
            'Optimizer constructor type must be a class or explicitly exported '
            'string, '
            f'but got {type(constructor_type)}')
    return _resolve_explicit_class('mmengine.optim.optimizer',
                                   constructor_type)


def _resolve_optimizer_class(optimizer_type):
    if inspect.isclass(optimizer_type):
        if not issubclass(optimizer_type, torch.optim.Optimizer):
            raise TypeError(
                'Optimizer class must inherit torch.optim.Optimizer, '
                f'but got {optimizer_type}')
        return optimizer_type

    if not isinstance(optimizer_type, str):
        raise TypeError(
            'Optimizer type must be a string or torch.optim.Optimizer class, '
            f'but got {type(optimizer_type)}')

    if optimizer_type in _SUPPORTED_TORCH_OPTIMIZER_CLASSES:
        return _SUPPORTED_TORCH_OPTIMIZER_CLASSES[optimizer_type]

    if optimizer_type == 'ZeroRedundancyOptimizer':
        from .zero_optimizer import ZeroRedundancyOptimizer
        return ZeroRedundancyOptimizer

    supported = ', '.join(
        sorted([*_SUPPORTED_TORCH_OPTIMIZER_CLASSES.keys(),
                'ZeroRedundancyOptimizer']))
    raise KeyError(
        f'Unsupported optimizer type "{optimizer_type}". '
        f'Supported optimizer types: {supported}')


def build_optimizer(cfg: Dict, params) -> torch.optim.Optimizer:
    """Build optimizer from config.

    只允许显式支持的 optimizer。

    Args:
        cfg (dict): Optimizer configuration.
        params (iterable): Model parameters to optimize.

    Returns:
        torch.optim.Optimizer: The built optimizer.
    """
    if not isinstance(cfg, dict):
        raise TypeError(f'Optimizer config must be a dict, but got {type(cfg)}')
    if params is None:
        raise TypeError('`params` is required to build an optimizer')

    cfg_ = cfg.copy()
    if 'type' not in cfg_:
        raise KeyError('Optimizer config must contain the key "type"')
    optimizer_type = cfg_.pop('type')
    optim_cls = _resolve_optimizer_class(optimizer_type)
    return optim_cls(params, **cfg_)


def build_optim_wrapper(model: nn.Module,
                        cfg: Union[dict, Config, ConfigDict]) -> BaseOptimWrapper:
    """Build function of OptimWrapper without registry.

    Args:
        model (nn.Module): Model to be optimized.
        cfg (dict): Config of optimizer wrapper.

    Returns:
        BaseOptimWrapper: The built optimizer wrapper.
    """
    optim_wrapper_cfg = copy.deepcopy(cfg)

    constructor_type = optim_wrapper_cfg.pop('constructor',
                                             'DefaultOptimWrapperConstructor')
    paramwise_cfg = optim_wrapper_cfg.pop('paramwise_cfg', None)

    # NPU 混合精度处理逻辑
    if is_npu_available() and not is_npu_support_full_precision():
        optim_wrapper_cfg['type'] = 'AmpOptimWrapper'

    optim_wrapper_cfg['type'] = _resolve_wrapper_class(
        optim_wrapper_cfg.get('type', 'OptimWrapper'))
    constructor_cls = _resolve_constructor_class(constructor_type)

    optim_wrapper_constructor = constructor_cls(
        optim_wrapper_cfg=optim_wrapper_cfg,
        paramwise_cfg=paramwise_cfg
    )

    optim_wrapper = optim_wrapper_constructor(model)

    return optim_wrapper
