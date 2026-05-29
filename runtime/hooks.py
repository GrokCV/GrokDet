"""Hook construction and dispatch for the lightweight runtime."""

from typing import Any, List

import mmengine.hooks  # noqa: F401
from mmengine.model import (ExponentialMovingAverage, MomentumAnnealingEMA,
                            StochasticWeightAverage)
from mmengine.registry import HOOKS, MODELS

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

SKIPPED_HOOK_TYPES = {
    'ProfilerHook':
    'profiler hooks are not wired into the simplified runtime yet.',
    'NPUProfilerHook':
    'profiler hooks are not wired into the simplified runtime yet.',
    'PrepareTTAHook':
    'test-time augmentation hooks are not used by the training runtime.',
    'EarlyStoppingHook':
    'early stopping is not wired into the simplified runtime yet.',
}


def register_mmengine_model_helpers() -> None:
    for cls in (StochasticWeightAverage, ExponentialMovingAverage,
                MomentumAnnealingEMA):
        if MODELS.get(cls.__name__) is None:
            MODELS.register_module(module=cls)


def sort_hooks_by_priority(hooks: List[Any]) -> List[Any]:

    def priority_value(hook: Any) -> int:
        priority = getattr(hook, 'priority', 'NORMAL')
        if isinstance(priority, str):
            return HOOK_PRIORITY_MAP.get(priority.upper(), HOOK_PRIORITY_MAP['NORMAL'])
        try:
            return int(priority)
        except (TypeError, ValueError):
            return HOOK_PRIORITY_MAP['NORMAL']

    return sorted(hooks, key=priority_value)


class HookManager:

    def __init__(self, hooks: List[Any]) -> None:
        self.hooks = sort_hooks_by_priority(hooks)

    def has_hook_type(self, hook_type: str) -> bool:
        return any(type(hook).__name__ == hook_type for hook in self.hooks)

    def get_hook(self, hook_type: str):
        for hook in self.hooks:
            if type(hook).__name__ == hook_type:
                return hook
        raise KeyError(f'Hook {hook_type} is not registered in the runtime')

    def call(self, stage: str, runner, **kwargs) -> None:
        for hook in self.hooks:
            method = getattr(hook, stage, None)
            if method is None:
                continue
            method(runner, **kwargs)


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
        if not isinstance(hook_cfg, dict):
            raise TypeError(
                f'default_hooks.{hook_name} must be a dict, but got '
                f'{type(hook_cfg)}')

        hook_type = str(hook_cfg.get('type', '')).split('.')[-1]
        if not hook_type:
            raise KeyError(f'default_hooks.{hook_name} must define type')

        if hook_type in SKIPPED_HOOK_TYPES:
            logger.info(
                f'Skipping default hook {hook_type}: {SKIPPED_HOOK_TYPES[hook_type]}'
            )
            continue

        hooks.append(HOOKS.build(hook_cfg))

    for hook_cfg in custom_hooks_cfg:
        if not isinstance(hook_cfg, dict):
            raise TypeError(
                f'Each custom hook must be a dict, but got {type(hook_cfg)}')
        hook_type = str(hook_cfg.get('type', '')).split('.')[-1]
        if not hook_type:
            raise KeyError('Each custom hook must define type')
        if hook_type in SKIPPED_HOOK_TYPES:
            logger.info(
                f'Skipping custom hook {hook_type}: {SKIPPED_HOOK_TYPES[hook_type]}'
            )
            continue
        hooks.append(HOOKS.build(hook_cfg))

    return HookManager(hooks)


def validate_runtime_hook_requirements(hook_manager: HookManager,
                                       loop_type: str) -> None:
    if not hook_manager.has_hook_type('LoggerHook'):
        raise RuntimeError(
            'default_hooks.logger with type LoggerHook is required.')
    if not hook_manager.has_hook_type('ParamSchedulerHook'):
        raise RuntimeError(
            'default_hooks.param_scheduler with type ParamSchedulerHook is required.'
        )
    if not hook_manager.has_hook_type('CheckpointHook'):
        raise RuntimeError(
            'default_hooks.checkpoint with type CheckpointHook is required.')
    if hook_manager.has_hook_type('RuntimeInfoHook'):
        raise NotImplementedError(
            'RuntimeInfoHook is not supported by the simplified train runtime.')

    checkpoint_hook = hook_manager.get_hook('CheckpointHook')
    checkpoint_by_epoch = bool(getattr(checkpoint_hook, 'by_epoch', True))
    if loop_type == 'IterBasedTrainLoop' and checkpoint_by_epoch:
        raise RuntimeError(
            'IterBasedTrainLoop requires CheckpointHook(by_epoch=False).')
