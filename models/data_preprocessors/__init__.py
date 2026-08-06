# Copyright (c) OpenMMLab. All rights reserved.
from .data_preprocessor import (BatchFixedSizePad, BatchResize,
                                BatchSyncRandomResize, BoxInstDataPreprocessor,
                                DetDataPreprocessor,
                                MultiBranchDataPreprocessor)
from .reid_data_preprocessor import ReIDDataPreprocessor
from .track_data_preprocessor import TrackDataPreprocessor

__all__ = [
    'DetDataPreprocessor', 'BatchSyncRandomResize', 'BatchFixedSizePad',
    'MultiBranchDataPreprocessor', 'BatchResize', 'BoxInstDataPreprocessor',
    'TrackDataPreprocessor', 'ReIDDataPreprocessor'
]

# Register in MODELS for BaseModel/BaseDetector data_preprocessor build path
from mmengine.registry import MODELS
MODELS.register_module(module=DetDataPreprocessor)
MODELS.register_module(module=MultiBranchDataPreprocessor)
MODELS.register_module(module=BoxInstDataPreprocessor)
MODELS.register_module(module=TrackDataPreprocessor)
MODELS.register_module(module=ReIDDataPreprocessor)