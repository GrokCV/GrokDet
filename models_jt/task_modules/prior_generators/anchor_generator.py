"""Anchor prior generator matching ``models/task_modules/prior_generators``."""

from ...ops.boxes import grid_priors, resolve_anchor_scales


class AnchorGenerator:
    """Standard anchor generator for multi-level FPN feature maps."""

    def __init__(self,
                 strides,
                 ratios,
                 scales=None,
                 base_sizes=None,
                 octave_base_scale=None,
                 scales_per_octave=None,
                 centers=None,
                 **kwargs) -> None:
        self.strides = list(strides)
        self.ratios = list(ratios)
        self.scales = resolve_anchor_scales(dict(
            scales=scales,
            octave_base_scale=octave_base_scale if octave_base_scale is not None else 4,
            scales_per_octave=scales_per_octave if scales_per_octave is not None else 3))
        self.base_sizes = list(base_sizes) if base_sizes is not None else list(self.strides)
        self.centers = (
            [tuple(c) for c in centers]
            if centers is not None else [(0, 0)] * len(self.strides)
        )
        self.num_base_priors = [len(self.ratios) * len(self.scales)] * len(self.strides)

    def single_level_grid_priors(self, featmap_size, level_idx: int):
        height, width = featmap_size
        return grid_priors(
            height, width,
            self.strides[level_idx],
            self.base_sizes[level_idx],
            self.centers[level_idx],
            self.ratios,
            self.scales)

    def grid_priors(self, featmap_sizes):
        return [
            self.single_level_grid_priors(size, level)
            for level, size in enumerate(featmap_sizes)
        ]
