# Copyright (c) OpenMMLab. All rights reserved.
import importlib
from contextlib import contextmanager
from typing import Any, Callable, Dict, Optional


class Registry:
    def __init__(self, name: str):
        self.name = name
        # Keep a simple scope field for compatibility with mmcv/mmengine
        # helper messages and context switching APIs.
        self.scope = 'mmengine'
        self._module_dict: Dict[str, Callable] = {}
        self.children: Dict[str, 'Registry'] = {}

    @property
    def module_dict(self):
        return self._module_dict

    def get(self, key: str):
        return self._module_dict.get(key, None)

    def register_module(self,
                        name: Optional[str] = None,
                        module=None,
                        force: bool = False):
        if module is not None:
            module_name = name or module.__name__
            if (not force) and module_name in self._module_dict:
                raise KeyError(
                    f'{module_name} is already registered in {self.name}')
            self._module_dict[module_name] = module
            return module

        def _register(cls_or_func):
            module_name = name or cls_or_func.__name__
            if (not force) and module_name in self._module_dict:
                raise KeyError(
                    f'{module_name} is already registered in {self.name}')
            self._module_dict[module_name] = cls_or_func
            return cls_or_func

        return _register

    def build(self, cfg: dict, default_args: Optional[dict] = None):
        return build_from_cfg(cfg, self, default_args)

    @contextmanager
    def switch_scope_and_registry(self, scope: Optional[str]):
        """Compatibility API used by mmcv build helpers.

        This trimmed repo does not maintain full default-scope stacks,
        so we return a matching child registry when available and
        otherwise fall back to the current registry.
        """
        if scope is None:
            yield self
            return

        target = self.children.get(scope, self)
        yield target


def _resolve_type(obj_type: Any, registry: Optional[Registry]):
    if callable(obj_type):
        return obj_type

    if not isinstance(obj_type, str):
        raise TypeError(f'type must be a str or callable, but got {type(obj_type)}')

    if registry is not None:
        module = registry.get(obj_type)
        if module is not None:
            return module

    # Fallback for weight initializers in this repository.
    init_aliases = {
        'Constant': 'ConstantInit',
        'Xavier': 'XavierInit',
        'Normal': 'NormalInit',
        'TruncNormal': 'TruncNormalInit',
        'Uniform': 'UniformInit',
        'Kaiming': 'KaimingInit',
        'Caffe2Xavier': 'Caffe2XavierInit',
        'Pretrained': 'PretrainedInit'
    }
    if obj_type in init_aliases:
        mod = importlib.import_module('mmengine.model.weight_init')
        return getattr(mod, init_aliases[obj_type])

    # Support dotted import path as a final fallback.
    if '.' in obj_type:
        module_path, class_name = obj_type.rsplit('.', 1)
        mod = importlib.import_module(module_path)
        return getattr(mod, class_name)

    raise KeyError(f'Cannot find type "{obj_type}" in registry')


def build_from_cfg(cfg: dict,
                   registry: Optional[Registry] = None,
                   default_args: Optional[dict] = None):
    if not isinstance(cfg, dict):
        raise TypeError(f'cfg must be a dict, but got {type(cfg)}')

    cfg_ = cfg.copy()
    args = {} if default_args is None else default_args.copy()
    args.update(cfg_)

    if 'type' not in args:
        raise KeyError('`cfg` must contain the key "type"')

    obj_type = args.pop('type')
    obj_cls = _resolve_type(obj_type, registry)
    return obj_cls(**args)


class DefaultScope:
    _instances: Dict[str, 'DefaultScope'] = {}

    def __init__(self, instance_name: str, scope_name: Optional[str] = None):
        self.instance_name = instance_name
        self.scope_name = scope_name

    @classmethod
    def get_instance(cls, instance_name: str, scope_name: Optional[str] = None):
        if instance_name not in cls._instances:
            cls._instances[instance_name] = cls(instance_name, scope_name)
        return cls._instances[instance_name]

    @staticmethod
    def get_current_instance():
        return None


MODELS = Registry('model')
WEIGHT_INITIALIZERS = Registry('weight_initializer')
MODEL_WRAPPERS = Registry('model_wrapper')

DATASETS = Registry('dataset')
DATA_SAMPLERS = Registry('data_sampler')
TRANSFORMS = Registry('transform')
FUNCTIONS = Registry('function')

OPTIMIZERS = Registry('optimizer')
OPTIM_WRAPPERS = Registry('optim_wrapper')
OPTIM_WRAPPER_CONSTRUCTORS = Registry('optim_wrapper_constructor')
PARAM_SCHEDULERS = Registry('param_scheduler')

RUNNERS = Registry('runner')
LOOPS = Registry('loop')
HOOKS = Registry('hook')
LOG_PROCESSORS = Registry('log_processor')
EVALUATOR = Registry('evaluator')
VISUALIZERS = Registry('visualizer')
VISBACKENDS = Registry('vis_backend')


__all__ = [
    'Registry', 'build_from_cfg', 'DefaultScope', 'MODELS',
    'WEIGHT_INITIALIZERS', 'MODEL_WRAPPERS', 'DATASETS', 'DATA_SAMPLERS',
    'TRANSFORMS', 'FUNCTIONS', 'OPTIMIZERS', 'OPTIM_WRAPPERS',
    'OPTIM_WRAPPER_CONSTRUCTORS', 'PARAM_SCHEDULERS', 'RUNNERS', 'LOOPS',
    'HOOKS', 'LOG_PROCESSORS', 'EVALUATOR', 'VISUALIZERS', 'VISBACKENDS'
]
