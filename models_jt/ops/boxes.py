"""Anchor grids and delta decoding for Jittor inference."""

import math

import jittor as jt
import numpy as np


def grid_priors(height, width, stride, base_size, center, ratios, scales):
    x_stride, y_stride = (stride, stride) if np.isscalar(stride) else stride
    ratios = np.sqrt(np.asarray(ratios, dtype=np.float32))[:, None]
    scales = np.asarray(scales, dtype=np.float32)[None, :]
    widths = (base_size / ratios * scales).ravel() * 0.5
    heights = (base_size * ratios * scales).ravel() * 0.5
    x, y = center
    anchors = np.stack([x - widths, y - heights, x + widths, y + heights], axis=1)
    rows, cols = np.indices((height, width), dtype=np.float32)
    x = cols.ravel() * x_stride
    y = rows.ravel() * y_stride
    shifts = np.stack([x, y, x, y], axis=1)
    return jt.array((anchors[None, :, :] + shifts[:, None, :]).reshape(-1, 4))


def decode_boxes(priors, deltas, means, stds, img_shape):
    deltas = deltas * jt.array(stds).float32() + jt.array(means).float32()
    sizes = priors[:, 2:] - priors[:, :2]
    centers = (priors[:, 2:] + priors[:, :2]) * 0.5
    predicted_centers = centers + deltas[:, :2] * sizes
    max_ratio = abs(math.log(16 / 1000))
    half_sizes = deltas[:, 2:].clamp(-max_ratio, max_ratio).exp() * sizes * 0.5
    lo, hi = predicted_centers - half_sizes, predicted_centers + half_sizes
    h, w = img_shape[:2]
    return jt.stack((lo[:, 0].clamp(0, w), lo[:, 1].clamp(0, h),
                     hi[:, 0].clamp(0, w), hi[:, 1].clamp(0, h)), dim=1)
