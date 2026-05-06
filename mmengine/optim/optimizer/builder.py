# Copyright (c) OpenMMLab. All rights reserved.
import copy
import inspect
from typing import Dict, List, Optional, Union

import torch
import torch.nn as nn

from mmengine.config import Config, ConfigDict
from mmengine.device import is_npu_available, is_npu_support_full_precision
from mmengine.registry import (OPTIM_WRAPPER_CONSTRUCTORS, OPTIM_WRAPPERS,
                               OPTIMIZERS)
from .base import BaseOptimWrapper
from utils.builder import get_module_class
import warnings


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

def build_optimizer(cfg: Optional[Dict] = None,
                    params=None,
                    module=None,
                    name: Optional[str] = None) -> torch.optim.Optimizer:
    """Build optimizer from config.

    替代原有的 OPTIMIZERS.build(cfg)，直接从 torch.optim 实例化。

    Args:
        cfg (dict, optional): Optimizer configuration.
        params (iterable, optional): Model parameters to optimize.
        module (type, optional): Optimizer class to register.
        name (str, optional): Alias used while registering optimizer class.

    Returns:
        torch.optim.Optimizer: The built optimizer.
    """
    if module is not None:
        module_name = name or module.__name__
        if OPTIMIZERS.get(module_name) is None:
            OPTIMIZERS.register_module(name=module_name, module=module)
        return module

    if cfg is None or params is None:
        raise TypeError('`cfg` and `params` are required when `module` is not set')

    if not isinstance(cfg, dict):
        raise TypeError(f'Optimizer config must be a dict, but got {type(cfg)}')

    cfg_ = cfg.copy()
    optimizer_type = cfg_.pop('type')

    if inspect.isclass(optimizer_type) and issubclass(optimizer_type,
                                                      torch.optim.Optimizer):
        optim_cls = optimizer_type
    # 1. 优先从注册器中获取，兼容历史 build 路径
    elif OPTIMIZERS.get(optimizer_type) is not None:
        optim_cls = OPTIMIZERS.get(optimizer_type)
    # 2. 再尝试从 torch.optim 获取
    elif hasattr(torch.optim, optimizer_type):
        optim_cls = getattr(torch.optim, optimizer_type)
    # 3. 如果是特殊名称 (例如原来的 Adafactor 处理)
    elif optimizer_type == 'TorchAdafactor':
        optim_cls = getattr(torch.optim, 'Adafactor')
    else:
        raise ValueError(
            f'Unsupported optimizer type: {optimizer_type}. '
            'Only registered optimizers or torch.optim optimizers are '
            'allowed in this builder.')

    return optim_cls(params, **cfg_)



def register_torch_optimizers() -> List[str]:
    """Register optimizers in ``torch.optim`` to the ``OPTIMIZERS`` registry.

    Returns:
        List[str]: A list of registered optimizers' name.
    """
    torch_optimizers = []
    for module_name in dir(torch.optim):
        if module_name.startswith('__'):
            continue
        _optim = getattr(torch.optim, module_name)
        if inspect.isclass(_optim) and issubclass(_optim,
                                                  torch.optim.Optimizer):
            if module_name == 'Adafactor':
                build_optimizer(
                    name='TorchAdafactor', module=_optim)
            else:
                build_optimizer(module=_optim)
            torch_optimizers.append(module_name)
    return torch_optimizers


TORCH_OPTIMIZERS = register_torch_optimizers()


def register_torch_npu_optimizers() -> List[str]:
    """Register optimizers in ``torch npu`` to the ``OPTIMIZERS`` registry.

    Returns:
        List[str]: A list of registered optimizers' name.
    """
    if not is_npu_available():
        return []

    import torch_npu
    if not hasattr(torch_npu, 'optim'):
        return []

    torch_npu_optimizers = []
    for module_name in dir(torch_npu.optim):
        # if module_name.startswith('__') or module_name in OPTIMIZERS:
        #     continue
        _optim = getattr(torch_npu.optim, module_name)
        if inspect.isclass(_optim) and issubclass(_optim,
                                                  torch.optim.Optimizer):
            build_optimizer(module=_optim)
            torch_npu_optimizers.append(module_name)
    return torch_npu_optimizers


NPU_OPTIMIZERS = register_torch_npu_optimizers()


def register_dadaptation_optimizers() -> List[str]:
    """Register optimizers in ``dadaptation`` to the ``OPTIMIZERS`` registry.

    Returns:
        List[str]: A list of registered optimizers' name.
    """
    dadaptation_optimizers = []
    try:
        import dadaptation
    except ImportError:
        pass
    else:
        for module_name in ['DAdaptAdaGrad', 'DAdaptAdam', 'DAdaptSGD']:
            _optim = getattr(dadaptation, module_name)
            if inspect.isclass(_optim) and issubclass(_optim,
                                                      torch.optim.Optimizer):
                build_optimizer(module=_optim)
                dadaptation_optimizers.append(module_name)
    return dadaptation_optimizers


DADAPTATION_OPTIMIZERS = register_dadaptation_optimizers()


def register_lion_optimizers() -> List[str]:
    """Register Lion optimizer to the ``OPTIMIZERS`` registry.

    Returns:
        List[str]: A list of registered optimizers' name.
    """
    optimizers = []
    try:
        from lion_pytorch import Lion
    except ImportError:
        pass
    else:
        build_optimizer(module=Lion)
        optimizers.append('Lion')
    return optimizers


LION_OPTIMIZERS = register_lion_optimizers()


def register_sophia_optimizers() -> List[str]:
    """Register Sophia optimizer to the ``OPTIMIZERS`` registry.

    Returns:
        List[str]: A list of registered optimizers' name.
    """
    optimizers = []
    try:
        import Sophia
    except ImportError:
        pass
    else:
        for module_name in dir(Sophia):
            _optim = getattr(Sophia, module_name)
            if inspect.isclass(_optim) and issubclass(_optim,
                                                      torch.optim.Optimizer):
                try:
                    build_optimizer(module=_optim)
                    optimizers.append(module_name)
                except Exception as e:
                    warnings.warn(f"Failed to import {module_name} for {e}")
    return optimizers


SOPHIA_OPTIMIZERS = register_sophia_optimizers()


def register_bitsandbytes_optimizers() -> List[str]:
    """Register optimizers in ``bitsandbytes`` to the ``OPTIMIZERS`` registry.

    In the `bitsandbytes` library, optimizers that have the same name as the
    default optimizers in PyTorch are prefixed with ``bnb_``. For example,
    ``bnb_Adagrad``.

    Returns:
        List[str]: A list of registered optimizers' name.
    """
    dadaptation_optimizers = []
    try:
        import bitsandbytes as bnb
    # import bnb may trigger cuda related error without nvidia gpu resources
    except (ImportError, RuntimeError):
        pass
    else:
        optim_classes = inspect.getmembers(
            bnb.optim, lambda _optim: (inspect.isclass(_optim) and issubclass(
                _optim, torch.optim.Optimizer)))
        for name, optim_cls in optim_classes:
            # if name in OPTIMIZERS:
            #     name = f'bnb_{name}'
            try:
                build_optimizer(module=optim_cls, name=name)
            except Exception as e:
                warnings.warn(f"Failed to import {optim_cls.__name__} for {e}")
            dadaptation_optimizers.append(name)
    return dadaptation_optimizers


BITSANDBYTES_OPTIMIZERS = register_bitsandbytes_optimizers()


def register_transformers_optimizers():
    transformer_optimizers = []
    try:
        from transformers import Adafactor
    except ImportError:
        pass
    else:
        try:
            build_optimizer(name='Adafactor', module=Adafactor)
        except Exception as e:
            warnings.warn(f"Failed to import Adafactor for {e}")
        transformer_optimizers.append('Adafactor')
    return transformer_optimizers


TRANSFORMERS_OPTIMIZERS = register_transformers_optimizers()


# def build_optim_wrapper(model: nn.Module,
#                         cfg: Union[dict, Config, ConfigDict]) -> OptimWrapper:
#     """Build function of OptimWrapper.
#
#     If ``constructor`` is set in the ``cfg``, this method will build an
#     optimizer wrapper constructor, and use optimizer wrapper constructor to
#     build the optimizer wrapper. If ``constructor`` is not set, the
#     ``DefaultOptimWrapperConstructor`` will be used by default.
#
#     Args:
#         model (nn.Module): Model to be optimized.
#         cfg (dict): Config of optimizer wrapper, optimizer constructor and
#             optimizer.
#
#     Returns:
#         OptimWrapper: The built optimizer wrapper.
#     """
#     optim_wrapper_cfg = copy.deepcopy(cfg)
#     constructor_type = optim_wrapper_cfg.pop('constructor',
#                                              'DefaultOptimWrapperConstructor')
#     paramwise_cfg = optim_wrapper_cfg.pop('paramwise_cfg', None)
#
#     # Since the current generation of NPU(Ascend 910) only supports
#     # mixed precision training, here we turn on mixed precision
#     # to make the training normal
#     if is_npu_available() and not is_npu_support_full_precision():
#         optim_wrapper_cfg['type'] = 'AmpOptimWrapper'
#
#     optim_wrapper_constructor = OPTIM_WRAPPER_CONSTRUCTORS.build(
#         dict(
#             type=constructor_type,
#             optim_wrapper_cfg=optim_wrapper_cfg,
#             paramwise_cfg=paramwise_cfg))
#     optim_wrapper = optim_wrapper_constructor(model)
#     return optim_wrapper


def build_optim_wrapper(model: nn.Module,
                        cfg: Union[dict, Config, ConfigDict]) -> BaseOptimWrapper:
    """Build function of OptimWrapper without Registry.

    此函数不再使用 OPTIM_WRAPPER_CONSTRUCTORS.build，而是直接实例化类。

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
