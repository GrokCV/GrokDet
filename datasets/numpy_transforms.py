"""Detection and segmentation transforms using NumPy boxes until preprocessing."""
from mmcv.transforms import LoadImageFromFile
from mmcv.transforms import RandomFlip as MMCVRandomFlip, Resize as MMCVResize
import numpy as np
from datasets.transforms.formatting import PackDetInputs
from datasets.transforms.loading import LoadAnnotations as DetectionAnnotations
from datasets.transforms.loading import LoadPanopticAnnotations as PanopticAnnotations


class LoadAnnotations(DetectionAnnotations):
    def __init__(self, **kwargs):
        super().__init__(box_type=None, **kwargs)


class LoadPanopticAnnotations(PanopticAnnotations):
    def __init__(self, **kwargs):
        super().__init__(box_type=None, **kwargs)


class Resize(MMCVResize):
    def _resize_bboxes(self, results):
        if results.get('gt_bboxes') is not None:
            boxes = results['gt_bboxes']
            scale = np.tile(np.asarray(results['scale_factor'], dtype=boxes.dtype), 2)
            boxes = boxes * scale
            if self.clip_object_border:
                boxes[:, 0::2] = np.clip(boxes[:, 0::2], 0, results['img_shape'][1])
                boxes[:, 1::2] = np.clip(boxes[:, 1::2], 0, results['img_shape'][0])
            results['gt_bboxes'] = boxes

    def transform(self, results):
        results = super().transform(results)
        if results.get('gt_masks') is not None:
            if self.keep_ratio:
                results['gt_masks'] = results['gt_masks'].rescale(results['scale'])
            else:
                results['gt_masks'] = results['gt_masks'].resize(results['img_shape'])
        return results


class RandomFlip(MMCVRandomFlip):
    def _flip(self, results):
        super()._flip(results)
        if results.get('gt_masks') is not None:
            results['gt_masks'] = results['gt_masks'].flip(results['flip_direction'])


__all__ = ['LoadImageFromFile', 'LoadAnnotations', 'Resize', 'RandomFlip',
           'PackDetInputs', 'LoadPanopticAnnotations']
