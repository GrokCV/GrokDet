"""Static package whitelists for GrokDet explicit catalogs.

Every logical package key maps deterministically to a concrete Python package
path. Catalog resolution imports only the requested package on demand and still
enforces strict ``__all__`` export checks—never heuristic file scanning.
"""

from typing import Dict

COMMON_CATALOG_MODULES: Dict[str, str] = {
    'datasets': 'datasets',
    'datasets.samplers': 'datasets.samplers',
    'datasets.transforms': 'datasets.transforms',
    'evaluation.metrics': 'evaluation.metrics',
    'evaluation.evaluator': 'evaluation.evaluator',
    'mmcv.transforms': 'mmcv.transforms',
    'mmengine.dataset': 'mmengine.dataset',
    'runtime.task_hooks': 'runtime.task_hooks',
    'visualization': 'visualization',
}

PYTORCH_CATALOG_MODULES: Dict[str, str] = {
    **COMMON_CATALOG_MODULES,
    'models.detectors': 'models.detectors',
    'models.mot': 'models.mot',
    'models.vis': 'models.vis',
    'models.reid': 'models.reid',
    'models.backbones': 'models.backbones',
    'models.necks': 'models.necks',
    'models.losses': 'models.losses',
    'models.language_models': 'models.language_models',
    'models.data_preprocessors': 'models.data_preprocessors',
    'models.layers': 'models.layers',
    'models.layers.transformer': 'models.layers.transformer',
    'models.dense_heads': 'models.dense_heads',
    'models.seg_heads': 'models.seg_heads',
    'models.seg_heads.panoptic_fusion_heads': 'models.seg_heads.panoptic_fusion_heads',
    'models.roi_heads': 'models.roi_heads',
    'models.roi_heads.bbox_heads': 'models.roi_heads.bbox_heads',
    'models.roi_heads.mask_heads': 'models.roi_heads.mask_heads',
    'models.roi_heads.roi_extractors': 'models.roi_heads.roi_extractors',
    'models.roi_heads.shared_heads': 'models.roi_heads.shared_heads',
    'models.task_modules.assigners': 'models.task_modules.assigners',
    'models.task_modules.coders': 'models.task_modules.coders',
    'models.task_modules.prior_generators': 'models.task_modules.prior_generators',
    'models.task_modules.samplers': 'models.task_modules.samplers',
    'models.task_modules.tracking': 'models.task_modules.tracking',
    'models.trackers': 'models.trackers',
    'models.tracking_heads': 'models.tracking_heads',
    'mmcv.cnn': 'mmcv.cnn',
    'mmcv.cnn.bricks': 'mmcv.cnn.bricks',
    'mmengine.optim': 'mmengine.optim',
    'mmengine.optim.optimizer': 'mmengine.optim.optimizer',
}

JITTOR_CATALOG_MODULES: Dict[str, str] = {
    **COMMON_CATALOG_MODULES,
    'runtime.task_hooks': 'runtime.task_hooks.jittor_hooks',
    'datasets.transforms': 'datasets.numpy_transforms',
    'models.detectors': 'models_jt.detectors',
    'models.mot': 'models_jt.mot',
    'models.task_modules.assigners': 'models_jt.task_modules.assigners',
    'models.task_modules.coders': 'models_jt.task_modules.coders',
    'models.task_modules.prior_generators': 'models_jt.task_modules.prior_generators',
    'models.task_modules.samplers': 'models_jt.task_modules.samplers',
    'models.task_modules.tracking': 'models_jt.task_modules.tracking',
    'models.trackers': 'models_jt.trackers',
    'models.reid': 'models_jt.reid',
    'models.backbones': 'models_jt.backbones',
    'models.necks': 'models_jt.necks',
    'models.dense_heads': 'models_jt.dense_heads',
    'models.roi_heads': 'models_jt.roi_heads',
    'models.roi_heads.bbox_heads': 'models_jt.roi_heads.bbox_heads',
    'models.roi_heads.mask_heads': 'models_jt.roi_heads.mask_heads',
    'models.roi_heads.roi_extractors': 'models_jt.roi_heads.roi_extractors',
    'models.seg_heads': 'models_jt.seg_heads',
    'models.seg_heads.panoptic_fusion_heads': 'models_jt.seg_heads.panoptic_fusion_heads',
    'models.language_models': 'models_jt.language_models',
    'models.layers': 'models_jt.layers',
    'models.layers.transformer': 'models_jt.layers.transformer',
    'models.losses': 'models_jt.losses',
    'models.data_preprocessors': 'models_jt.data_preprocessors',
    'mmengine.optim': 'backends.jittor_schedulers',
}
