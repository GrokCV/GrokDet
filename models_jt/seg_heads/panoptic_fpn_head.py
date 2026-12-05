"""Jittor semantic head and heuristic fusion for Panoptic FPN."""
import jittor as jt
import numpy as np
from jittor import nn
from mmengine.structures import PixelData

INSTANCE_OFFSET = 1000


class ConvGroupNorm(nn.Module):
    def __init__(self, in_channels, out_channels, groups):
        super().__init__()
        self.conv = nn.Conv(in_channels, out_channels, 3, padding=1, bias=False)
        self.gn = nn.GroupNorm(groups, out_channels)

    def execute(self, feature):
        return nn.relu(self.gn(self.conv(feature)))


class ConvUpsample(nn.Module):
    def __init__(self, level, in_channels, inner_channels, groups):
        super().__init__()
        self.upsample_count = level
        self.conv = nn.ModuleList([
            ConvGroupNorm(in_channels if i == 0 else inner_channels,
                          inner_channels, groups)
            for i in range(max(1, level))])

    def execute(self, feature):
        for i, layer in enumerate(self.conv):
            feature = layer(feature)
            if i < self.upsample_count:
                feature = nn.interpolate(feature, scale_factor=2, mode='bilinear',
                                         align_corners=False)
        return feature


class PanopticFPNHead(nn.Module):
    def __init__(self, num_stuff_classes, num_things_classes, in_channels,
                 inner_channels, start_level, end_level, norm_cfg,
                 conv_cfg=None, loss_seg=None):
        super().__init__()
        self.num_things_classes = num_things_classes
        self.num_stuff_classes = num_stuff_classes
        self.ignore_index = (loss_seg or {}).get('ignore_index', 255)
        self.loss_seg_weight = (loss_seg or {}).get('loss_weight', 0.5)
        self.start_level = start_level
        self.conv_upsample_layers = nn.ModuleList([
            ConvUpsample(level, in_channels, inner_channels, norm_cfg['num_groups'])
            for level in range(start_level, end_level)])
        self.conv_logits = nn.Conv(inner_channels, num_stuff_classes + 1, 1)

    def execute(self, features):
        maps = [layer(features[self.start_level + i])
                for i, layer in enumerate(self.conv_upsample_layers)]
        return self.conv_logits(jt.stack(maps, dim=0).sum(dim=0))

    def predict(self, features, samples):
        scores = nn.interpolate(self(features), size=samples[0].batch_input_shape,
                                mode='bilinear', align_corners=False)
        labels = []
        for i, sample in enumerate(samples):
            h, w = sample.img_shape[:2]
            restored = nn.interpolate(scores[i:i + 1, :, :h, :w],
                                      size=sample.ori_shape[:2], mode='bilinear',
                                      align_corners=False)[0]
            labels.append(jt.argmax(restored, dim=0)[0].numpy())
        return labels


class HeuristicFusionHead(nn.Module):
    def __init__(self, num_stuff_classes, num_things_classes):
        super().__init__()
        self.num_things_classes = num_things_classes
        self.void_id = num_things_classes + num_stuff_classes

    def predict(self, instances, semantic_labels, cfg):
        panoptic = semantic_labels.astype(np.int32) + self.num_things_classes
        occupied = np.zeros(panoptic.shape, dtype=bool)
        instance_id = 1
        for i in np.argsort(-instances.scores, kind='stable'):
            mask = instances.masks[i].astype(bool)
            area = np.count_nonzero(mask)
            if not area or np.count_nonzero(occupied & mask) / (area + 1e-5) > cfg.mask_overlap:
                continue
            unoccluded = mask & ~occupied
            panoptic[unoccluded] = int(instances.labels[i]) + instance_id * INSTANCE_OFFSET
            occupied |= unoccluded
            instance_id += 1

        ids, counts = np.unique(panoptic % INSTANCE_OFFSET, return_counts=True)
        small_stuff = ids[(ids >= self.num_things_classes) & (counts < cfg.stuff_area_limit)]
        panoptic[np.isin(panoptic, small_stuff)] = self.void_id
        return PixelData(sem_seg=panoptic[None])
