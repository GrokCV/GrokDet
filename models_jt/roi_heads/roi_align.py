"""Single-scale RoI feature extractor backed by native Jittor RoIAlign."""

import math

import jittor as jt
import numpy as np
from jittor import nn

from ..ops.roi_align import roi_align


class SingleRoIExtractor(nn.Module):
    """Map proposals to FPN levels and extract RoI features via native RoIAlign."""

    def __init__(self, roi_layer, out_channels, featmap_strides, finest_scale=56, **kwargs):
        super().__init__()
        output_size = roi_layer['output_size']
        if isinstance(output_size, int):
            self.output_size = (int(output_size), int(output_size))
        else:
            self.output_size = (int(output_size[0]), int(output_size[1]))
        self.sampling_ratio = int(roi_layer.get('sampling_ratio', 0))
        self.aligned = bool(roi_layer.get('aligned', True))
        self.out_channels = int(out_channels)
        self.strides = list(featmap_strides)
        self.finest_scale = float(finest_scale)

    def map_roi_levels(self, boxes: jt.Var) -> jt.Var:
        sizes = (boxes[:, 2:] - boxes[:, :2]).maximum(0.0)
        scale = (sizes[:, 0] * sizes[:, 1]).sqrt()
        levels = ((scale / self.finest_scale + 1e-6).log() / math.log(2.0)).floor()
        return levels.clamp(0, len(self.strides) - 1)

    def execute(self, features, boxes: jt.Var, image_index: int = 0) -> jt.Var:
        out_h, out_w = self.output_size
        if boxes.shape[0] == 0:
            return jt.zeros((0, self.out_channels, out_h, out_w), dtype='float32')

        levels = self.map_roi_levels(boxes)
        chunks, order_parts = [], []
        for level, stride in enumerate(self.strides):
            selected = jt.where(levels == level)[0]
            if not selected.numel():
                continue
            feature = features[level][image_index:image_index + 1]
            chunks.append(roi_align(
                feature,
                boxes[selected] / float(stride),
                output_size=self.output_size,
                sampling_ratio=self.sampling_ratio,
                aligned=self.aligned))
            order_parts.append(selected)

        if not chunks:
            return jt.zeros((0, self.out_channels, out_h, out_w), dtype='float32')
        order = jt.concat(order_parts).numpy()
        inv_order = jt.array(np.argsort(order).astype(np.int32)).stop_grad()
        return jt.concat(chunks, dim=0)[inv_order]
