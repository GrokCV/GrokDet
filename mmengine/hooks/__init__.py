# Copyright (c) OpenMMLab. All rights reserved.
"""MMEngine runtime hooks."""

from mmengine.utils.package_utils import load_lazy_export

_MODULES = {
    'Hook': 'hook',
    'IterTimerHook': 'iter_timer_hook',
    'DistSamplerSeedHook': 'sampler_seed_hook',
    'ParamSchedulerHook': 'param_scheduler_hook',
    'SyncBuffersHook': 'sync_buffer_hook',
    'EmptyCacheHook': 'empty_cache_hook',
    'CheckpointHook': 'checkpoint_hook',
    'LoggerHook': 'logger_hook',
    'NaiveVisualizationHook': 'naive_visualization_hook',
    'EMAHook': 'ema_hook',
    'RuntimeInfoHook': 'runtime_info_hook',
    'ProfilerHook': 'profiler_hook',
    'PrepareTTAHook': 'test_time_aug_hook',
    'NPUProfilerHook': 'profiler_hook',
    'EarlyStoppingHook': 'early_stopping_hook',
}

__all__ = list(_MODULES)


def __getattr__(name):
    return load_lazy_export(name, _MODULES, globals())
