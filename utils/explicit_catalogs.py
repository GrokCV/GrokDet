from functools import lru_cache
from types import ModuleType
from typing import Any, Dict, Iterable


@lru_cache(maxsize=1)
def _get_supported_modules() -> Dict[str, ModuleType]:
    """Return statically defined package->module mapping.

    This keeps symbol resolution explicit and avoids string-based dynamic
    imports via importlib.
    """
    import datasets
    import datasets.samplers as datasets_samplers
    import datasets.transforms as datasets_transforms
    import evaluation.evaluator as evaluation_evaluator
    import evaluation.metrics as evaluation_metrics
    import mmcv.cnn as mmcv_cnn
    import mmcv.cnn.bricks as mmcv_cnn_bricks
    import mmcv.transforms as mmcv_transforms
    import mmengine.dataset as mmengine_dataset
    import mmengine.optim as mmengine_optim
    import mmengine.optim.optimizer as mmengine_optim_optimizer
    import models.backbones as models_backbones
    import models.data_preprocessors as models_data_preprocessors
    import models.dense_heads as models_dense_heads
    import models.detectors as models_detectors
    import models.mot as models_mot
    import models.reid as models_reid
    import models.language_models as models_language_models
    import models.layers as models_layers
    import models.layers.transformer as models_layers_transformer
    import models.losses as models_losses
    import models.necks as models_necks
    import models.roi_heads as models_roi_heads
    import models.roi_heads.bbox_heads as models_roi_heads_bbox_heads
    import models.roi_heads.mask_heads as models_roi_heads_mask_heads
    import models.roi_heads.roi_extractors as models_roi_heads_roi_extractors
    import models.roi_heads.shared_heads as models_roi_heads_shared_heads
    import models.seg_heads as models_seg_heads
    import models.seg_heads.panoptic_fusion_heads as models_seg_heads_panoptic
    import models.task_modules.assigners as models_task_modules_assigners
    import models.task_modules.coders as models_task_modules_coders
    import models.task_modules.prior_generators as models_task_modules_priors
    import models.task_modules.samplers as models_task_modules_samplers
    import models.task_modules.tracking as models_task_modules_tracking
    import models.trackers as models_trackers
    import models.tracking_heads as models_tracking_heads
    import models.vis as models_vis
    import runtime.task_hooks as runtime_task_hooks
    import visualization as grokdet_visualization

    return {
        'models.detectors': models_detectors,
        'models.mot': models_mot,
        'models.vis': models_vis,
        'models.reid': models_reid,
        'models.backbones': models_backbones,
        'models.necks': models_necks,
        'models.losses': models_losses,
        'models.language_models': models_language_models,
        'models.data_preprocessors': models_data_preprocessors,
        'models.layers': models_layers,
        'models.layers.transformer': models_layers_transformer,
        'models.dense_heads': models_dense_heads,
        'models.seg_heads': models_seg_heads,
        'models.seg_heads.panoptic_fusion_heads': models_seg_heads_panoptic,
        'models.roi_heads': models_roi_heads,
        'models.roi_heads.bbox_heads': models_roi_heads_bbox_heads,
        'models.roi_heads.mask_heads': models_roi_heads_mask_heads,
        'models.roi_heads.roi_extractors': models_roi_heads_roi_extractors,
        'models.roi_heads.shared_heads': models_roi_heads_shared_heads,
        'models.task_modules.assigners': models_task_modules_assigners,
        'models.task_modules.coders': models_task_modules_coders,
        'models.task_modules.prior_generators': models_task_modules_priors,
        'models.task_modules.samplers': models_task_modules_samplers,
        'models.task_modules.tracking': models_task_modules_tracking,
        'models.trackers': models_trackers,
        'models.tracking_heads': models_tracking_heads,
        'datasets': datasets,
        'datasets.samplers': datasets_samplers,
        'datasets.transforms': datasets_transforms,
        'evaluation.metrics': evaluation_metrics,
        'evaluation.evaluator': evaluation_evaluator,
        'mmcv.transforms': mmcv_transforms,
        'mmcv.cnn': mmcv_cnn,
        'mmcv.cnn.bricks': mmcv_cnn_bricks,
        'mmengine.optim': mmengine_optim,
        'mmengine.dataset': mmengine_dataset,
        'mmengine.optim.optimizer': mmengine_optim_optimizer,
        'runtime.task_hooks': runtime_task_hooks,
        'visualization': grokdet_visualization,
    }


def _validate_export_names(package_key: str,
                           export_names: Iterable[Any]) -> Dict[str, None]:
    validated: Dict[str, None] = {}
    duplicates = []

    for symbol_name in export_names:
        if not isinstance(symbol_name, str) or not symbol_name:
            raise TypeError(
                f'Package "{package_key}" must define __all__ as a sequence '
                'of non-empty strings.')
        if symbol_name in validated:
            duplicates.append(symbol_name)
        else:
            validated[symbol_name] = None

    if duplicates:
        raise ValueError(
            f'Package "{package_key}" defines duplicate exports in __all__: '
            f'{duplicates}')

    return validated


def build_catalog(package_key: str, module: ModuleType) -> Dict[str, Any]:
    """Build a strict symbol catalog from explicit package exports.

    The catalog only accepts names declared in ``module.__all__`` and bound
    directly on the imported package module. Missing exports raise
    immediately instead of falling back to dynamic resolution.
    """
    export_names = getattr(module, '__all__', None)
    if export_names is None:
        raise KeyError(
            f'Package "{package_key}" does not define __all__. '
            'Please make its explicit exports visible before using it in the '
            'build path.')
    if not isinstance(export_names, (list, tuple)):
        raise TypeError(
            f'Package "{package_key}" must define __all__ as a list or tuple, '
            f'but got {type(export_names)}')

    validated = _validate_export_names(package_key, export_names)
    module_exports = vars(module)
    missing = [name for name in validated if name not in module_exports]
    if missing:
        raise AttributeError(
            f'Catalog for "{package_key}" is incomplete. Missing explicit '
            f'exports from module namespace: {missing}')

    return {name: module_exports[name] for name in validated}


@lru_cache(maxsize=None)
def get_explicit_catalog(package_key: str) -> Dict[str, Any]:
    """Return a static symbol catalog for known package keys.

    Each supported package is imported directly and its explicit ``__all__``
    exports are turned into a strict build catalog.
    """
    supported_modules = _get_supported_modules()
    if package_key not in supported_modules:
        raise KeyError(
            f'Unsupported explicit catalog package: {package_key}. '
            'Please add it to utils.explicit_catalogs.get_explicit_catalog '
            'before using it in the build path.')

    module = supported_modules[package_key]
    return build_catalog(package_key, module)
