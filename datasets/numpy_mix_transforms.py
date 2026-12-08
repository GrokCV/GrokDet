# Copyright (c) OpenMMLab. All rights reserved.
"""YOLOX augmentations with NumPy boxes, matching the shared transform API."""
import math

import cv2
import numpy as np
from mmcv.image import imresize
from mmcv.transforms import BaseTransform
from mmcv.transforms.utils import cache_randomness


def _clip(boxes, height, width):
    boxes[:, 0::2] = boxes[:, 0::2].clip(0, width)
    boxes[:, 1::2] = boxes[:, 1::2].clip(0, height)


def _store(results, image, boxes, labels, flags, clip):
    height, width = image.shape[:2]
    if clip:
        _clip(boxes, height, width)
    inside = ((boxes[:, 0] < width) & (boxes[:, 1] < height)
              & (boxes[:, 2] > 0) & (boxes[:, 3] > 0))
    results.update(img=image,
                   img_shape=image.shape[:2],
                   gt_bboxes=boxes[inside],
                   gt_bboxes_labels=labels[inside],
                   gt_ignore_flags=flags[inside])
    return results


class Mosaic(BaseTransform):

    def __init__(self,
                 img_scale=(640, 640),
                 center_ratio_range=(.5, 1.5),
                 bbox_clip_border=True,
                 pad_val=114.,
                 prob=1.):
        if not 0 <= prob <= 1:
            raise ValueError('Mosaic prob must be in [0, 1]')
        self.img_scale, self.center_ratio_range = img_scale, center_ratio_range
        self.bbox_clip_border, self.pad_val, self.prob = bbox_clip_border, pad_val, prob

    @cache_randomness
    def get_indexes(self, dataset):
        return [np.random.randint(len(dataset)) for _ in range(3)]

    def transform(self, results):
        if np.random.uniform() > self.prob:
            return results
        width, height = self.img_scale
        image = np.full((height * 2, width * 2) + results['img'].shape[2:],
                        self.pad_val,
                        dtype=results['img'].dtype)
        cx = int(np.random.uniform(*self.center_ratio_range) * width)
        cy = int(np.random.uniform(*self.center_ratio_range) * height)
        boxes, labels, flags = [], [], []
        for index, patch in enumerate([results] + results['mix_results']):
            img = patch['img']
            h, w = img.shape[:2]
            ratio = min(height / h, width / w)
            img = imresize(img, (int(w * ratio), int(h * ratio)))
            h, w = img.shape[:2]
            left, top = index % 2 == 0, index < 2
            x1, x2 = (max(cx - w, 0), cx) if left else (cx,
                                                        min(cx + w, width * 2))
            y1, y2 = (max(cy - h, 0), cy) if top else (cy,
                                                       min(cy + h, height * 2))
            crop_x = w - (x2 - x1) if left else 0
            crop_y = h - (y2 - y1) if top else 0
            image[y1:y2, x1:x2] = img[crop_y:crop_y + y2 - y1,
                                      crop_x:crop_x + x2 - x1]
            boxes.append(patch['gt_bboxes'] * ratio +
                         np.array([x1 - crop_x, y1 - crop_y] * 2, np.float32))
            labels.append(patch['gt_bboxes_labels'])
            flags.append(patch['gt_ignore_flags'])
        return _store(results, image, np.concatenate(boxes),
                      np.concatenate(labels), np.concatenate(flags),
                      self.bbox_clip_border)


class MixUp(BaseTransform):

    def __init__(self,
                 img_scale=(640, 640),
                 ratio_range=(.5, 1.5),
                 flip_ratio=.5,
                 pad_val=114.,
                 max_iters=15,
                 bbox_clip_border=True):
        self.dynamic_scale, self.ratio_range = img_scale, ratio_range
        self.flip_ratio, self.pad_val, self.max_iters = flip_ratio, pad_val, max_iters
        self.bbox_clip_border = bbox_clip_border

    @cache_randomness
    def get_indexes(self, dataset):
        for _ in range(self.max_iters):
            index = np.random.randint(len(dataset))
            if len(dataset[index]['gt_bboxes']):
                break
        return index

    def transform(self, results):
        if len(results['mix_results']) != 1:
            raise ValueError('MixUp requires exactly one extra image')
        extra = results['mix_results'][0]
        if not len(extra['gt_bboxes']):
            return results
        jitter = np.random.uniform(*self.ratio_range)
        flip = np.random.uniform() > self.flip_ratio
        source = extra['img']
        width, height = self.dynamic_scale
        # Float canvas matches the upstream resize rounding before uint8 paste.
        canvas = np.ones((height, width) + source.shape[2:],
                         dtype=source.dtype) * self.pad_val
        ratio = min(height / source.shape[0], width / source.shape[1])
        source = imresize(
            source,
            (int(source.shape[1] * ratio), int(source.shape[0] * ratio)))
        canvas[:source.shape[0], :source.shape[1]] = source
        canvas = imresize(canvas, (int(width * jitter), int(height * jitter)))
        ratio *= jitter
        if flip:
            canvas = canvas[:, ::-1]
        oh, ow = canvas.shape[:2]
        th, tw = results['img'].shape[:2]
        padded = np.full((max(oh, th), max(ow, tw)) + source.shape[2:],
                         self.pad_val, np.uint8)
        padded[:oh, :ow] = canvas
        y = np.random.randint(padded.shape[0] -
                              th) if padded.shape[0] > th else 0
        x = np.random.randint(padded.shape[1] -
                              tw) if padded.shape[1] > tw else 0
        boxes = extra['gt_bboxes'] * ratio
        if self.bbox_clip_border:
            _clip(boxes, oh, ow)
        if flip:
            boxes[:, [0, 2]] = ow - boxes[:, [2, 0]]
        boxes -= np.array([x, y, x, y], np.float32)
        if self.bbox_clip_border:
            _clip(boxes, th, tw)
        image = (.5 * results['img'].astype(np.float32) +
                 .5 * padded[y:y + th, x:x + tw].astype(np.float32)).astype(
                     np.uint8)
        return _store(
            results, image, np.concatenate((results['gt_bboxes'], boxes)),
            np.concatenate(
                (results['gt_bboxes_labels'], extra['gt_bboxes_labels'])),
            np.concatenate(
                (results['gt_ignore_flags'], extra['gt_ignore_flags'])), False)


class RandomAffine(BaseTransform):

    def __init__(self,
                 max_rotate_degree=10.,
                 max_translate_ratio=.1,
                 scaling_ratio_range=(.5, 1.5),
                 max_shear_degree=2.,
                 border=(0, 0),
                 border_val=(114, 114, 114),
                 bbox_clip_border=True):
        if not 0 <= max_translate_ratio <= 1 or not 0 < scaling_ratio_range[
                0] <= scaling_ratio_range[1]:
            raise ValueError('Invalid affine translation or scaling range')
        self.max_rotate_degree, self.max_translate_ratio = max_rotate_degree, max_translate_ratio
        self.scaling_ratio_range, self.max_shear_degree = scaling_ratio_range, max_shear_degree
        self.border, self.border_val, self.bbox_clip_border = border, border_val, bbox_clip_border

    @cache_randomness
    def _get_random_homography_matrix(self, height, width):
        angle = math.radians(
            np.random.uniform(-self.max_rotate_degree, self.max_rotate_degree))
        rotation = np.array([[np.cos(angle), -np.sin(angle), 0],
                             [np.sin(angle), np.cos(angle), 0], [0, 0, 1]],
                            np.float32)
        scale = np.random.uniform(*self.scaling_ratio_range)
        scaling = np.diag([scale, scale, 1]).astype(np.float32)
        shear_x, shear_y = np.tan(
            np.radians(
                np.random.uniform(-self.max_shear_degree,
                                  self.max_shear_degree, 2)))
        shear = np.array([[1, shear_x, 0], [shear_y, 1, 0], [0, 0, 1]],
                         np.float32)
        tx = np.random.uniform(-self.max_translate_ratio,
                               self.max_translate_ratio) * width
        ty = np.random.uniform(-self.max_translate_ratio,
                               self.max_translate_ratio) * height
        translation = np.array([[1, 0, tx], [0, 1, ty], [0, 0, 1]], np.float32)
        return translation @ shear @ rotation @ scaling

    def transform(self, results):
        if 'gt_masks' in results:
            raise NotImplementedError(
                'RandomAffine only supports bbox annotations')
        height = results['img'].shape[0] + self.border[1] * 2
        width = results['img'].shape[1] + self.border[0] * 2
        if min(height, width) <= 0:
            raise ValueError(
                'RandomAffine border produces a nonpositive image size')
        matrix = self._get_random_homography_matrix(height, width)
        image = cv2.warpPerspective(results['img'],
                                    matrix, (width, height),
                                    borderValue=self.border_val)
        boxes = results['gt_bboxes'].copy()
        if len(boxes):
            corners = boxes[:, [0, 1, 2, 1, 2, 3, 0, 3]].reshape(-1, 4, 2)
            points = np.concatenate(
                (corners, np.ones((*corners.shape[:2], 1), np.float32)),
                axis=-1)
            points = points @ matrix.T
            points = points[..., :2] / points[..., 2:]
            boxes = np.concatenate((points.min(1), points.max(1)), axis=1)
        return _store(results, image, boxes, results['gt_bboxes_labels'],
                      results['gt_ignore_flags'], self.bbox_clip_border)


class YOLOXHSVRandomAug(BaseTransform):

    def __init__(self, hue_delta=5, saturation_delta=30, value_delta=30):
        self.deltas = (hue_delta, saturation_delta, value_delta)

    @cache_randomness
    def _get_hsv_gains(self):
        return (np.random.uniform(-1, 1, 3) * self.deltas *
                np.random.randint(0, 2, 3)).astype(np.int16)

    def transform(self, results):
        image = results['img']
        gains = self._get_hsv_gains()
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.int16)
        hsv[..., 0] = (hsv[..., 0] + gains[0]) % 180
        hsv[..., 1:] = np.clip(hsv[..., 1:] + gains[1:], 0, 255)
        results['img'] = cv2.cvtColor(hsv.astype(image.dtype),
                                      cv2.COLOR_HSV2BGR)
        return results


__all__ = ['Mosaic', 'MixUp', 'RandomAffine', 'YOLOXHSVRandomAug']
