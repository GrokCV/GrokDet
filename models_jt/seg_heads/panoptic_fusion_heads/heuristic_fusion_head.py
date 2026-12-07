"""Heuristic panoptic fusion head matching ``models/seg_heads/panoptic_fusion_heads``."""

import jittor as jt
import numpy as np
from jittor import nn
from mmengine.structures import PixelData

from ...ops.boxes import as_numpy

INSTANCE_OFFSET = 1000


class HeuristicFusionHead(nn.Module):
    """Fuse instance segmentation masks with semantic segmentation labels."""

    def __init__(self, num_stuff_classes: int, num_things_classes: int, **kwargs) -> None:
        super().__init__()
        self.num_things_classes = int(num_things_classes)
        self.num_stuff_classes = int(num_stuff_classes)
        self.void_id = self.num_things_classes + self.num_stuff_classes

    def predict(self, instances, semantic_labels, cfg):
        semantic_np = as_numpy(semantic_labels)
        scores = as_numpy(instances.scores)
        labels = as_numpy(instances.labels)
        masks = as_numpy(instances.masks)
        panoptic = semantic_np.astype(np.int32) + self.num_things_classes
        occupied = np.zeros(panoptic.shape, dtype=bool)
        instance_id = 1
        for i in np.argsort(-scores, kind='stable'):
            mask = masks[i].astype(bool)
            area = np.count_nonzero(mask)
            if not area or np.count_nonzero(occupied & mask) / (area + 1e-5) > cfg.mask_overlap:
                continue
            unoccluded = mask & ~occupied
            panoptic[unoccluded] = int(labels[i]) + instance_id * INSTANCE_OFFSET
            occupied |= unoccluded
            instance_id += 1

        ids, counts = np.unique(panoptic % INSTANCE_OFFSET, return_counts=True)
        small_stuff = ids[(ids >= self.num_things_classes) & (counts < cfg.stuff_area_limit)]
        panoptic[np.isin(panoptic, small_stuff)] = self.void_id
        return PixelData(sem_seg=jt.array(panoptic[None], dtype='int32').stop_grad())
