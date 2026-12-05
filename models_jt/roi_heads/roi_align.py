"""MMCV-compatible, aligned average RoIAlign built with Jittor grid sampling."""

import jittor as jt
import numpy as np
from jittor import nn


class SingleRoIExtractor(nn.Module):
    def __init__(self, roi_layer, out_channels, featmap_strides, finest_scale=56):
        super().__init__()
        self.output_size = int(roi_layer['output_size'])
        self.sampling_ratio = int(roi_layer.get('sampling_ratio', 0))
        self.aligned = roi_layer.get('aligned', True)
        self.out_channels = out_channels
        self.strides = featmap_strides
        self.finest_scale = finest_scale

    def execute(self, features, boxes, image_index):
        if boxes.shape[0] == 0:
            return jt.zeros((0, self.out_channels, self.output_size, self.output_size))

        boxes_np = boxes.numpy()
        sizes = boxes_np[:, 2:] - boxes_np[:, :2]
        scale = np.sqrt(sizes[:, 0] * sizes[:, 1])
        levels = np.floor(np.log2(scale / self.finest_scale + 1e-6)).astype(int)
        levels = levels.clip(0, len(self.strides) - 1)
        chunks, indices = [], []
        for level, stride in enumerate(self.strides):
            selected = np.flatnonzero(levels == level)
            if not selected.size:
                continue
            rois = boxes_np[selected] / np.float32(stride)
            rois -= np.float32(0.5 if self.aligned else 0)
            extents = rois[:, 2:] - rois[:, :2]
            if not self.aligned:
                extents = extents.clip(min=1.0)
            counts = (np.ceil(extents / self.output_size).astype(int)
                      if self.sampling_ratio <= 0 else
                      np.full(extents.shape, self.sampling_ratio, dtype=int))
            for gw, gh in np.unique(counts, axis=0):
                gw, gh = int(gw), int(gh)
                group = np.flatnonzero((counts[:, 0] == gw) & (counts[:, 1] == gh))
                if gw <= 0 or gh <= 0:
                    chunks.append(jt.zeros((len(group), self.out_channels,
                                            self.output_size, self.output_size)))
                    indices.extend(selected[group])
                    continue
                feature = features[level][image_index:image_index + 1]
                for start in range(0, group.size, 32):
                    part = group[start:start + 32]
                    chunks.append(self._pool(feature, rois[part], extents[part], gh, gw))
                    indices.extend(selected[part])
        return jt.concat(chunks)[jt.array(np.argsort(indices).astype(np.int32))]

    def _pool(self, feature, rois, extents, gh, gw):
        size = self.output_size
        x = self._axis_samples(rois[:, 0], extents[:, 0], gw)
        y = self._axis_samples(rois[:, 1], extents[:, 1], gh)
        height, width = feature.shape[-2:]
        shape = (len(rois), size * gh, size * gw)
        grid_x = np.broadcast_to(x[:, None, :], shape)
        grid_y = np.broadcast_to(y[:, :, None], shape)
        valid = ((grid_x >= -1) & (grid_x <= width) &
                 (grid_y >= -1) & (grid_y <= height))
        grid = np.stack(((grid_x + 0.5) * (2.0 / width) - 1,
                         (grid_y + 0.5) * (2.0 / height) - 1), axis=-1)
        values = nn.grid_sample(feature, jt.array(grid.reshape(1, len(rois), -1, 2)),
                                mode='bilinear', padding_mode='border',
                                align_corners=False)[0].transpose(1, 0, 2)
        values = values * jt.array(valid.reshape(len(rois), 1, -1))
        values = values.reshape(len(rois), self.out_channels, size, gh, size, gw)
        return values.sum(dim=5).sum(dim=3) / (gh * gw)

    def _axis_samples(self, start, extent, count):
        stride = extent / np.float32(self.output_size)
        bins = np.arange(self.output_size, dtype=np.float32)
        steps = np.arange(count, dtype=np.float32) + 0.5
        coords = (start[:, None, None] + bins[None, :, None] * stride[:, None, None] +
                  steps[None, None, :] * stride[:, None, None] / np.float32(count))
        return coords.reshape(len(start), -1)
