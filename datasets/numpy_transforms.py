"""FCOS transforms operating on NumPy xyxy boxes until preprocessing."""
from mmcv.transforms import LoadImageFromFile, RandomFlip, Resize
from datasets.transforms.formatting import PackDetInputs
from datasets.transforms.loading import LoadAnnotations as DetectionAnnotations


class LoadAnnotations(DetectionAnnotations):
    def __init__(self, **kwargs):
        super().__init__(box_type=None, **kwargs)


__all__ = ['LoadImageFromFile', 'LoadAnnotations', 'Resize', 'RandomFlip',
           'PackDetInputs']
