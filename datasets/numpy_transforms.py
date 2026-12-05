"""Detection and segmentation transforms using NumPy boxes until preprocessing."""
import numpy as np

from datasets.transforms.formatting import PackDetInputs
from datasets.transforms.loading import LoadAnnotations as DetectionAnnotations
from datasets.transforms.loading import LoadPanopticAnnotations as PanopticAnnotations
from mmcv.image import imresize
from mmcv.transforms import BaseTransform, LoadImageFromFile
from mmcv.transforms import RandomFlip as MMCVRandomFlip, Resize as MMCVResize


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

    def _resize_seg(self, results):
        if results.get('gt_seg_map') is not None:
            results['gt_seg_map'] = imresize(
                results['gt_seg_map'], results['img_shape'][::-1],
                interpolation='nearest', backend=self.backend)

    def transform(self, results):
        results = super().transform(results)
        if results.get('gt_masks') is not None:
            results['gt_masks'] = results['gt_masks'].resize(results['img_shape'])
        return results


class RandomFlip(MMCVRandomFlip):
    def _flip(self, results):
        super()._flip(results)
        if results.get('gt_masks') is not None:
            results['gt_masks'] = results['gt_masks'].flip(results['flip_direction'])


class RandomCrop(BaseTransform):
    """Crop COCO images and their aligned NumPy annotations for DINO training."""

    def __init__(self, crop_size, crop_type='absolute', allow_negative_crop=False):
        if crop_type not in ('absolute', 'absolute_range'):
            raise ValueError(f'Unsupported detection crop type: {crop_type}')
        self.crop_size = tuple(crop_size)
        if min(self.crop_size) <= 0 or (crop_type == 'absolute_range' and crop_size[0] > crop_size[1]):
            raise ValueError(f'Invalid crop size: {crop_size}')
        self.crop_type = crop_type
        self.allow_negative_crop = allow_negative_crop

    def transform(self, results):
        height, width = results['img'].shape[:2]
        first, second = self.crop_size
        if self.crop_type == 'absolute_range':
            h = np.random.randint(min(height, first), min(height, second) + 1)
            w = np.random.randint(min(width, first), min(width, second) + 1)
        else:
            h, w = min(height, second), min(width, first)
        y = np.random.randint(height - h + 1)
        x = np.random.randint(width - w + 1)
        masks = results.get('gt_masks')
        if results.get('gt_bboxes') is not None:
            boxes = results['gt_bboxes'].copy()
            boxes[:, ::2] = np.clip(boxes[:, ::2] - x, 0, w)
            boxes[:, 1::2] = np.clip(boxes[:, 1::2] - y, 0, h)
            keep = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
            if not self.allow_negative_crop and not keep.any():
                return None
            results['gt_bboxes'] = boxes[keep]
            for key in ('gt_bboxes_labels', 'gt_ignore_flags', 'gt_instances_ids'):
                if results.get(key) is not None:
                    results[key] = results[key][keep]
            if masks is not None:
                masks = masks[np.flatnonzero(keep)]
        if masks is not None:
            results['gt_masks'] = masks.crop(np.array([x, y, x + w, y + h]))
        results['img'] = results['img'][y:y + h, x:x + w]
        results['img_shape'] = (h, w)
        if results.get('gt_seg_map') is not None:
            results['gt_seg_map'] = results['gt_seg_map'][y:y + h, x:x + w]
        transform = np.array([[1, 0, -x], [0, 1, -y], [0, 0, 1]], dtype=np.float32)
        previous = results.get('homography_matrix')
        results['homography_matrix'] = transform if previous is None else transform @ previous
        return results


class FixScaleResize(Resize):
    """Grounding DINO truncates the rescaled width and height to integers."""

    def _resize_img(self, results):
        if not self.keep_ratio or results.get('img') is None:
            return super()._resize_img(results)
        image = results['img']
        height, width = image.shape[:2]
        scale = results['scale']
        factor = min(max(scale) / max(height, width), min(scale) / min(height, width))
        size = (int(width * factor), int(height * factor))
        resized = imresize(image, size, interpolation=self.interpolation, backend=self.backend)
        results.update(img=resized, img_shape=resized.shape[:2],
                       scale_factor=(size[0] / width, size[1] / height), keep_ratio=True)


__all__ = ['LoadImageFromFile', 'LoadAnnotations', 'Resize', 'RandomFlip',
           'PackDetInputs', 'LoadPanopticAnnotations', 'FixScaleResize',
           'RandomCrop']
