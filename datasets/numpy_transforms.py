"""Detection and segmentation transforms using NumPy boxes until preprocessing."""
import numpy as np

from datasets.transforms.formatting import PackDetInputs, PackReIDInputs, PackTrackInputs
from datasets.transforms.frame_sampling import UniformRefFrameSample
from datasets.transforms.loading import LoadAnnotations as DetectionAnnotations
from datasets.transforms.loading import LoadPanopticAnnotations as PanopticAnnotations
from datasets.transforms.loading import LoadTrackAnnotations
from mmcv.image import bgr2hsv, hsv2bgr, imresize
from mmcv.transforms import BaseTransform, LoadImageFromFile
from mmcv.transforms import RandomFlip as MMCVRandomFlip, Resize as MMCVResize
from .numpy_mix_transforms import Mosaic, MixUp, RandomAffine, YOLOXHSVRandomAug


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

    def __init__(self, crop_size, crop_type='absolute', allow_negative_crop=False,
                 bbox_clip_border=True):
        if crop_type not in ('absolute', 'absolute_range'):
            raise ValueError(f'Unsupported detection crop type: {crop_type}')
        self.crop_size = tuple(crop_size)
        if min(self.crop_size) <= 0 or (crop_type == 'absolute_range' and crop_size[0] > crop_size[1]):
            raise ValueError(f'Invalid crop size: {crop_size}')
        self.crop_type = crop_type
        self.allow_negative_crop = allow_negative_crop
        self.bbox_clip_border = bool(bbox_clip_border)

    def transform(self, results):
        height, width = results['img'].shape[:2]
        first, second = self.crop_size
        if self.crop_type == 'absolute_range':
            h = np.random.randint(min(height, first), min(height, second) + 1)
            w = np.random.randint(min(width, first), min(width, second) + 1)
        else:
            h, w = min(height, first), min(width, second)
        y = np.random.randint(height - h + 1)
        x = np.random.randint(width - w + 1)
        masks = results.get('gt_masks')
        if results.get('gt_bboxes') is not None:
            boxes = results['gt_bboxes'].copy()
            boxes -= np.array([x, y, x, y], dtype=boxes.dtype)
            if self.bbox_clip_border:
                boxes[:, ::2] = np.clip(boxes[:, ::2], 0, w)
                boxes[:, 1::2] = np.clip(boxes[:, 1::2], 0, h)
            keep = ((boxes[:, 0] < w) & (boxes[:, 1] < h)
                    & (boxes[:, 2] > 0) & (boxes[:, 3] > 0)
                    & (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1]))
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


class FilterAnnotations(BaseTransform):
    """Filter invalid annotations using NumPy xyxy boxes and masks."""

    def __init__(self,
                 min_gt_bbox_wh=(1, 1),
                 min_gt_mask_area=1,
                 by_box=True,
                 by_mask=False,
                 keep_empty=True):
        assert by_box or by_mask
        self.min_gt_bbox_wh = min_gt_bbox_wh
        self.min_gt_mask_area = min_gt_mask_area
        self.by_box = by_box
        self.by_mask = by_mask
        self.keep_empty = keep_empty

    def transform(self, results):
        assert 'gt_bboxes' in results
        gt_bboxes = results['gt_bboxes']
        if gt_bboxes.shape[0] == 0:
            return results

        tests = []
        if self.by_box:
            widths = gt_bboxes[:, 2] - gt_bboxes[:, 0]
            heights = gt_bboxes[:, 3] - gt_bboxes[:, 1]
            tests.append((widths > self.min_gt_bbox_wh[0]) &
                         (heights > self.min_gt_bbox_wh[1]))
        if self.by_mask:
            assert 'gt_masks' in results
            tests.append(results['gt_masks'].areas >= self.min_gt_mask_area)

        keep = tests[0]
        for t in tests[1:]:
            keep = keep & t

        if not keep.any() and self.keep_empty:
            return None

        for key in ('gt_bboxes', 'gt_bboxes_labels', 'gt_ignore_flags',
                    'gt_instances_ids'):
            if results.get(key) is not None:
                results[key] = results[key][keep]
        if results.get('gt_masks') is not None:
            results['gt_masks'] = results['gt_masks'][np.flatnonzero(keep)]
        return results


class PhotoMetricDistortion(BaseTransform):
    """Apply sequential random photometric distortions to a BGR image."""

    def __init__(self,
                 brightness_delta=32,
                 contrast_range=(0.5, 1.5),
                 saturation_range=(0.5, 1.5),
                 hue_delta=18):
        self.brightness_delta = brightness_delta
        self.contrast_lower, self.contrast_upper = contrast_range
        self.saturation_lower, self.saturation_upper = saturation_range
        self.hue_delta = hue_delta

    def transform(self, results):
        assert 'img' in results, '`img` is not found in results'
        img = results['img'].astype(np.float32)

        mode = np.random.randint(2)
        if np.random.randint(2):
            img += np.random.uniform(-self.brightness_delta, self.brightness_delta)
        if mode == 1 and np.random.randint(2):
            img *= np.random.uniform(self.contrast_lower, self.contrast_upper)

        img = bgr2hsv(img)
        if np.random.randint(2):
            saturation = np.random.uniform(self.saturation_lower, self.saturation_upper)
            img[..., 1] *= saturation
            if saturation > 1:
                img[..., 1] = img[..., 1].clip(0, 1)
        if np.random.randint(2):
            img[..., 0] += np.random.uniform(-self.hue_delta, self.hue_delta)
            img[..., 0][img[..., 0] > 360] -= 360
            img[..., 0][img[..., 0] < 0] += 360
        img = hsv2bgr(img)

        if mode == 0 and np.random.randint(2):
            img *= np.random.uniform(self.contrast_lower, self.contrast_upper)
        if np.random.randint(2):
            img = img[..., np.random.permutation(3)]

        results['img'] = img
        return results


class Expand(BaseTransform):
    """Randomly expand image, NumPy bboxes, masks, and segmentation map."""

    def __init__(self,
                 mean=(0, 0, 0),
                 to_rgb=True,
                 ratio_range=(1, 4),
                 seg_ignore_label=None,
                 prob=0.5):
        self.to_rgb = to_rgb
        self.ratio_range = ratio_range
        self.mean = mean[::-1] if to_rgb else mean
        self.min_ratio, self.max_ratio = ratio_range
        self.seg_ignore_label = seg_ignore_label
        self.prob = prob

    def transform(self, results):
        if np.random.uniform(0, 1) > self.prob:
            return results
        assert 'img' in results, '`img` is not found in results'
        img = results['img']
        h, w, c = img.shape
        ratio = np.random.uniform(self.min_ratio, self.max_ratio)
        out_h, out_w = int(h * ratio), int(w * ratio)
        if np.all(np.asarray(self.mean) == self.mean[0]):
            expand_img = np.empty((out_h, out_w, c), img.dtype)
            expand_img.fill(self.mean[0])
        else:
            expand_img = np.full((out_h, out_w, c), self.mean, dtype=img.dtype)
        left = int(np.random.uniform(0, out_w - w)) if out_w > w else 0
        top = int(np.random.uniform(0, out_h - h)) if out_h > h else 0
        expand_img[top:top + h, left:left + w] = img
        results['img'] = expand_img
        results['img_shape'] = expand_img.shape[:2]

        if results.get('gt_bboxes') is not None:
            boxes = results['gt_bboxes'].copy()
            boxes[:, 0::2] += left
            boxes[:, 1::2] += top
            results['gt_bboxes'] = boxes

        if results.get('gt_masks') is not None:
            results['gt_masks'] = results['gt_masks'].expand(out_h, out_w, top, left)

        if results.get('gt_seg_map') is not None:
            gt_seg = results['gt_seg_map']
            fill_val = 255 if self.seg_ignore_label is None else self.seg_ignore_label
            expand_gt_seg = np.full((out_h, out_w), fill_val, dtype=gt_seg.dtype)
            expand_gt_seg[top:top + h, left:left + w] = gt_seg
            results['gt_seg_map'] = expand_gt_seg

        return results


class MinIoURandomCrop(BaseTransform):
    """Random crop with minimum IoU constraint for NumPy boxes and masks."""

    def __init__(self,
                 min_ious=(0.1, 0.3, 0.5, 0.7, 0.9),
                 min_crop_size=0.3,
                 bbox_clip_border=True):
        self.min_ious = min_ious
        self.sample_mode = (1, *min_ious, 0)
        self.min_crop_size = min_crop_size
        self.bbox_clip_border = bbox_clip_border

    @staticmethod
    def _patch_box_ious(patch, boxes):
        if len(boxes) == 0:
            return np.empty((0,), dtype=np.float32)
        lt = np.maximum(patch[:2].astype(np.float32), boxes[:, :2])
        rb = np.minimum(patch[2:].astype(np.float32), boxes[:, 2:])
        wh = np.maximum(rb - lt, 0.0)
        inter = wh[:, 0] * wh[:, 1]
        area1 = float((patch[2] - patch[0]) * (patch[3] - patch[1]))
        area2 = np.maximum(boxes[:, 2] - boxes[:, 0], 0.0) * np.maximum(
            boxes[:, 3] - boxes[:, 1], 0.0)
        union = area1 + area2 - inter
        return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)

    def transform(self, results):
        assert 'img' in results, '`img` is not found in results'
        assert 'gt_bboxes' in results, '`gt_bboxes` is not found in results'
        img = results['img']
        boxes = results['gt_bboxes']
        h, w = img.shape[:2]
        while True:
            mode = self.sample_mode[np.random.randint(len(self.sample_mode))]
            if mode == 1:
                return results

            min_iou = mode
            for _ in range(50):
                new_w = np.random.uniform(self.min_crop_size * w, w)
                new_h = np.random.uniform(self.min_crop_size * h, h)
                if new_h / new_w < 0.5 or new_h / new_w > 2:
                    continue

                left = np.random.uniform(0, w - new_w)
                top = np.random.uniform(0, h - new_h)
                patch = np.array(
                    (int(left), int(top), int(left + new_w), int(top + new_h)))
                if patch[2] == patch[0] or patch[3] == patch[1]:
                    continue

                overlaps = self._patch_box_ious(patch, boxes)
                if len(overlaps) > 0 and overlaps.min() < min_iou:
                    continue

                if len(overlaps) > 0:
                    centers_x = 0.5 * (boxes[:, 0] + boxes[:, 2])
                    centers_y = 0.5 * (boxes[:, 1] + boxes[:, 3])
                    mask = ((centers_x > patch[0]) & (centers_y > patch[1]) &
                            (centers_x < patch[2]) & (centers_y < patch[3]))
                    if not mask.any():
                        continue

                    cropped_boxes = boxes[mask].copy()
                    cropped_boxes[:, 0::2] -= patch[0]
                    cropped_boxes[:, 1::2] -= patch[1]
                    if self.bbox_clip_border:
                        cropped_boxes[:, 0::2] = np.clip(
                            cropped_boxes[:, 0::2], 0, patch[2] - patch[0])
                        cropped_boxes[:, 1::2] = np.clip(
                            cropped_boxes[:, 1::2], 0, patch[3] - patch[1])
                    results['gt_bboxes'] = cropped_boxes

                    for key in ('gt_ignore_flags', 'gt_bboxes_labels',
                                'gt_instances_ids'):
                        if results.get(key) is not None:
                            results[key] = results[key][mask]

                    if results.get('gt_masks') is not None:
                        results['gt_masks'] = results['gt_masks'][
                            np.flatnonzero(mask)].crop(patch)

                img = img[patch[1]:patch[3], patch[0]:patch[2]]
                results['img'] = img
                results['img_shape'] = img.shape[:2]
                if results.get('gt_seg_map') is not None:
                    results['gt_seg_map'] = results['gt_seg_map'][
                        patch[1]:patch[3], patch[0]:patch[2]]
                return results


__all__ = ['LoadImageFromFile', 'LoadAnnotations', 'Resize', 'RandomFlip',
           'PackDetInputs', 'LoadPanopticAnnotations', 'FixScaleResize',
           'RandomCrop', 'FilterAnnotations', 'PhotoMetricDistortion',
           'Expand', 'MinIoURandomCrop', 'PackTrackInputs', 'PackReIDInputs',
           'LoadTrackAnnotations', 'UniformRefFrameSample', 'Mosaic', 'MixUp',
           'RandomAffine', 'YOLOXHSVRandomAug']
