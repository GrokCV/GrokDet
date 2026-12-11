"""Hook construction and dispatch for the lightweight runtime."""

from typing import Any, List, Optional, Tuple, Type, Union

import backends
from mmengine.hooks.checkpoint_hook import CheckpointHook
from mmengine.hooks.logger_hook import LoggerHook
from mmengine.hooks.param_scheduler_hook import ParamSchedulerHook
from mmengine.registry import HOOKS
from utils.explicit_catalogs import get_explicit_catalog

from .common import to_plain_dict

HOOK_PRIORITY_MAP = {
    'HIGHEST': 0,
    'VERY_HIGH': 10,
    'HIGH': 30,
    'ABOVE_NORMAL': 40,
    'NORMAL': 50,
    'BELOW_NORMAL': 60,
    'LOW': 70,
    'VERY_LOW': 90,
    'LOWEST': 100,
}

UNSUPPORTED_HOOK_TYPES = {
    'ProfilerHook':
    'profiler hooks are not wired into the simplified runtime yet.',
    'NPUProfilerHook':
    'profiler hooks are not wired into the simplified runtime yet.',
    'PrepareTTAHook':
    'test-time augmentation hooks are not used by the training runtime.',
    'EarlyStoppingHook':
    'early stopping is not wired into the simplified runtime yet.',
    'RuntimeInfoHook':
    'RuntimeInfoHook is not supported by the simplified train runtime.',
}


def register_mmengine_model_helpers() -> None:
    backends.register_hook_helpers()


def normalize_hook_priority(priority: Any) -> Any:
    """Validate and normalize an MMEngine-style hook priority."""
    if isinstance(priority, bool):
        raise TypeError('Hook priority must be a string or integer, not bool.')
    if isinstance(priority, str):
        normalized = priority.upper()
        if normalized not in HOOK_PRIORITY_MAP:
            supported = ', '.join(HOOK_PRIORITY_MAP)
            raise ValueError(
                f'Unknown hook priority "{priority}". Supported priorities: '
                f'{supported}.')
        return normalized
    if isinstance(priority, int):
        return priority
    raise TypeError(
        f'Hook priority must be a string or integer, but got {type(priority)}.')


def resolve_runtime_hook_cls(hook_type: Any) -> Optional[Type]:
    """Resolve hook class from task_hooks catalog or MMEngine HOOKS."""
    if isinstance(hook_type, type):
        return hook_type
    if not isinstance(hook_type, str) or not hook_type:
        return None
    hook_type_name = hook_type.split('.')[-1]
    task_hook_cls = get_explicit_catalog('runtime.task_hooks').get(
        hook_type_name)
    if task_hook_cls is not None:
        return task_hook_cls
    return HOOKS.get(hook_type)


def build_runtime_hook(hook_cfg: dict):
    """Build one hook without forwarding runner metadata to its constructor.

    MMEngine treats ``priority`` as registration metadata rather than a hook
    constructor argument. The lightweight runtime owns hook registration, so
    it must reproduce that separation explicitly.
    """
    cfg = hook_cfg.copy()
    configured_priority = cfg.pop('priority', None)
    hook_type = cfg.get('type')
    hook_type_name = (hook_type.split('.')[-1]
                      if isinstance(hook_type, str) else None)
    task_hook_cls = get_explicit_catalog('runtime.task_hooks').get(
        hook_type_name)
    if task_hook_cls is not None:
        cfg.pop('type')
        hook = task_hook_cls(**cfg)
    else:
        hook = HOOKS.build(cfg)
    if configured_priority is not None:
        hook.priority = normalize_hook_priority(configured_priority)
    else:
        # Validate class-level priorities as well, so misspellings do not
        # silently alter lifecycle ordering.
        hook.priority = normalize_hook_priority(
            getattr(hook, 'priority', 'NORMAL'))
    return hook


def sort_hooks_by_priority(hooks: List[Any]) -> List[Any]:

    def priority_value(hook: Any) -> int:
        priority = normalize_hook_priority(
            getattr(hook, 'priority', 'NORMAL'))
        if isinstance(priority, str):
            return HOOK_PRIORITY_MAP[priority]
        return priority

    return sorted(hooks, key=priority_value)


def _matches_hook_type(
        hook: Any,
        hook_type: Union[str, Type, Tuple[Type, ...]]) -> bool:
    if isinstance(hook_type, (type, tuple)):
        return isinstance(hook, hook_type)
    return type(hook).__name__ == hook_type


class HookManager:

    def __init__(self, hooks: List[Any]) -> None:
        self.hooks = sort_hooks_by_priority(hooks)

    def has_hook_type(
            self,
            hook_type: Union[str, Type, Tuple[Type, ...]]) -> bool:
        return any(_matches_hook_type(hook, hook_type) for hook in self.hooks)

    def get_hook(self, hook_type: Union[str, Type, Tuple[Type, ...]]):
        for hook in self.hooks:
            if _matches_hook_type(hook, hook_type):
                return hook
        name = (hook_type.__name__ if isinstance(hook_type, type)
                else str(hook_type))
        raise KeyError(f'Hook {name} is not registered in the runtime')

    def call(self, stage: str, runner, **kwargs) -> None:
        for hook in self.hooks:
            method = getattr(hook, stage, None)
            if method is None:
                continue
            method(runner, **kwargs)


def _is_checkpoint_hook_cfg(hook_cfg: dict) -> bool:
    hook_cls = resolve_runtime_hook_cls(hook_cfg.get('type'))
    if hook_cls is not None:
        return issubclass(hook_cls, CheckpointHook)
    return str(hook_cfg.get('type', '')).split('.')[-1] == 'CheckpointHook'


def _build_and_validate_hook(hook_cfg: Any, label: str, logger):
    if not isinstance(hook_cfg, dict):
        raise TypeError(
            f'{label} must be a dict, but got {type(hook_cfg)}')

    raw_type = hook_cfg.get('type', None)
    if isinstance(raw_type, type):
        hook_type = raw_type.__name__
    else:
        hook_type = str(raw_type or '').split('.')[-1]
    if not hook_type:
        raise KeyError(f'{label} must define type')

    if hook_type in UNSUPPORTED_HOOK_TYPES:
        raise NotImplementedError(
            f'{label} uses unsupported {hook_type}: '
            f'{UNSUPPORTED_HOOK_TYPES[hook_type]}')

    if _is_checkpoint_hook_cfg(hook_cfg):
        validate_checkpoint_hook_cfg(hook_cfg, label)
        if checkpoint_hook_uses_auto(hook_cfg):
            logger.info(
                f'{label}.save_best="auto" is enabled; '
                'MMEngine CheckpointHook will use the first validation metric '
                'returned by the evaluator.')
        elif checkpoint_hook_uses_inferred_rule(hook_cfg):
            logger.info(
                f'{label}.rule is not set; MMEngine '
                'CheckpointHook will infer the comparison rule from '
                'save_best.')

    hook = build_runtime_hook(hook_cfg)
    for base in type(hook).__mro__:
        if base.__name__ in UNSUPPORTED_HOOK_TYPES:
            raise NotImplementedError(
                f'{label} uses unsupported {base.__name__}: '
                f'{UNSUPPORTED_HOOK_TYPES[base.__name__]}')
    return hook


def build_runtime_hooks(cfg, logger) -> HookManager:
    register_mmengine_model_helpers()

    hooks = []
    default_hooks_cfg = to_plain_dict(cfg.get('default_hooks', {}))
    custom_hooks_cfg = to_plain_dict(cfg.get('custom_hooks', []))

    if not isinstance(default_hooks_cfg, dict):
        raise TypeError(
            f'default_hooks must be a dict, but got {type(default_hooks_cfg)}')
    if not isinstance(custom_hooks_cfg, list):
        raise TypeError(
            f'custom_hooks must be a list, but got {type(custom_hooks_cfg)}')

    for hook_name, hook_cfg in default_hooks_cfg.items():
        hooks.append(
            _build_and_validate_hook(
                hook_cfg, f'default_hooks.{hook_name}', logger))

    for hook_cfg in custom_hooks_cfg:
        hooks.append(
            _build_and_validate_hook(hook_cfg, 'custom_hooks[]', logger))

    return HookManager(hooks)


def checkpoint_hook_uses_auto(hook_cfg) -> bool:
    if not _is_checkpoint_hook_cfg(hook_cfg):
        return False
    save_best = hook_cfg.get('save_best', None)
    if isinstance(save_best, list):
        return 'auto' in save_best
    return save_best == 'auto'


def checkpoint_hook_uses_inferred_rule(hook_cfg) -> bool:
    if not _is_checkpoint_hook_cfg(hook_cfg):
        return False
    return hook_cfg.get('save_best', None) is not None and hook_cfg.get(
        'rule', None) is None


def validate_checkpoint_hook_cfg(hook_cfg, hook_name: str) -> None:
    if not _is_checkpoint_hook_cfg(hook_cfg):
        return

    save_best = hook_cfg.get('save_best', None)
    if save_best is None:
        return

    if not isinstance(save_best, (str, list)):
        raise TypeError(
            f'{hook_name}.save_best must be a string, a list of strings, '
            f'or None, but got {type(save_best)}.')

    save_best_keys = save_best if isinstance(save_best, list) else [save_best]
    if not all(isinstance(key, str) for key in save_best_keys):
        raise TypeError(f'{hook_name}.save_best entries must be strings.')
    if 'auto' in save_best_keys and len(save_best_keys) != 1:
        raise ValueError(
            f'{hook_name}.save_best may contain "auto" only by itself, '
            'matching MMEngine CheckpointHook semantics.')

    rule = hook_cfg.get('rule', None)
    if rule is not None and not isinstance(rule, (str, list)):
        raise TypeError(
            f'{hook_name}.rule must be a string, a list of strings, or None, '
            f'but got {type(rule)}.')
    if isinstance(rule, list) and not all(isinstance(item, str) for item in rule):
        raise TypeError(f'{hook_name}.rule entries must be strings.')


def validate_runtime_hook_requirements(hook_manager: HookManager,
                                       loop_type: str) -> None:
    if not hook_manager.has_hook_type(LoggerHook):
        raise RuntimeError(
            'default_hooks.logger with type LoggerHook is required.')
    if not hook_manager.has_hook_type(ParamSchedulerHook):
        raise RuntimeError(
            'default_hooks.param_scheduler with type ParamSchedulerHook is required.'
        )
    if not hook_manager.has_hook_type(CheckpointHook):
        raise RuntimeError(
            'default_hooks.checkpoint with type CheckpointHook is required.')
    if hook_manager.has_hook_type('RuntimeInfoHook'):
        raise NotImplementedError(
            'RuntimeInfoHook is not supported by the simplified train runtime.')

    checkpoint_hook = hook_manager.get_hook(CheckpointHook)
    checkpoint_by_epoch = bool(getattr(checkpoint_hook, 'by_epoch', True))
    if loop_type == 'IterBasedTrainLoop' and checkpoint_by_epoch:
        raise RuntimeError(
            'IterBasedTrainLoop requires CheckpointHook(by_epoch=False).')
