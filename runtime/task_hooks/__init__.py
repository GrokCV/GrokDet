# Copyright (c) OpenMMLab. All rights reserved.
"""GrokDet task-specific hooks."""

from mmengine.utils.package_utils import load_lazy_export

_MODULES = {
    'CheckInvalidLossHook': 'checkloss_hook',
    'MeanTeacherHook': 'mean_teacher_hook',
    'MemoryProfilerHook': 'memory_profiler_hook',
    'NumClassCheckHook': 'num_class_check_hook',
    'PipelineSwitchHook': 'pipeline_switch_hook',
    'SetEpochInfoHook': 'set_epoch_info_hook',
    'SyncNormHook': 'sync_norm_hook',
    'YOLOXModeSwitchHook': 'yolox_mode_switch_hook',
    'DetVisualizationHook': 'visualization_hook',
    'TrackVisualizationHook': 'visualization_hook',
    'GroundingVisualizationHook': 'visualization_hook',
}

__all__ = list(_MODULES)


def __getattr__(name):
    return load_lazy_export(name, _MODULES, globals())
