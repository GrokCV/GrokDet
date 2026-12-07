# Copyright (c) OpenMMLab. All rights reserved.
# Native Jittor port of GrokDet / MMDetection SORTTracker.
import jittor as jt
from jittor import nn
import numpy as np
try:
    from motmetrics.lap import linear_sum_assignment
except ImportError:
    linear_sum_assignment = None

from .base_tracker import BaseTracker, bbox_overlaps, xyxy_to_cxcyah


class SORTTracker(BaseTracker):
    confirm_first_frame = False

    def __init__(self, obj_score_thr=0.3,
                 reid=dict(num_samples=10, img_scale=(256, 128),
                           img_norm_cfg=None, match_score_thr=2.0), match_iou_thr=0.7,
                 num_tentatives=3, **kwargs):
        if linear_sum_assignment is None:
            raise RuntimeError(
                'motmetrics is not installed; install it with: pip install motmetrics')
        super().__init__(**kwargs)
        self.obj_score_thr = obj_score_thr
        self.reid = reid
        self.match_iou_thr = match_iou_thr
        self.num_tentatives = num_tentatives

    @property
    def with_reid(self):
        return self.reid is not None

    def crop_imgs(self, img, meta_info, bboxes, rescale=False):
        """Match integer crop + bilinear resize, including border clamping.

        Batched grid_sample avoids one CUDA compilation for each crop shape.
        The grid clamps to the crop's border before mapping into the image.
        """
        h, w = meta_info['img_shape'][:2]
        img = img[:, :, :h, :w]
        boxes = bboxes.copy()
        if rescale:
            sx, sy = meta_info['scale_factor']
            boxes *= np.asarray([sx, sy, sx, sy], np.float32)
        boxes[:, 0] = np.clip(boxes[:, 0], 0, w - 1)
        boxes[:, 1] = np.clip(boxes[:, 1], 0, h - 1)
        boxes[:, 2] = np.clip(boxes[:, 2], 1, w)
        boxes[:, 3] = np.clip(boxes[:, 3], 1, h)
        boxes = boxes.astype(np.int32)
        boxes[:, 2:] = np.maximum(boxes[:, 2:], boxes[:, :2] + 1)
        oh, ow = self.reid.get('img_scale', (h, w))
        if not len(boxes):
            return jt.zeros((0, 3, oh, ow))
        grid = np.empty((len(boxes), oh, ow, 2), np.float32)
        for k, (x1, y1, x2, y2) in enumerate(boxes):
            x = (np.arange(ow, dtype=np.float32) + .5) * ((x2 - x1) / ow) - .5
            y = (np.arange(oh, dtype=np.float32) + .5) * ((y2 - y1) / oh) - .5
            x = np.clip(x, 0, x2 - x1 - 1) + x1
            y = np.clip(y, 0, y2 - y1 - 1) + y1
            grid[k, :, :, 0] = (2 * (x + .5) / w - 1)[None, :]
            grid[k, :, :, 1] = (2 * (y + .5) / h - 1)[:, None]
        # A single tall output grid samples one input without duplicating the image.
        grid = jt.array(grid.reshape(1, len(boxes) * oh, ow, 2))
        crops = nn.grid_sample(img, grid, mode='bilinear',
                               padding_mode='border', align_corners=False)
        return crops.reshape(3, len(boxes), oh, ow).permute(1, 0, 2, 3)

    def track(self, model=None, img=None, data_sample=None,
              data_preprocessor=None, rescale=False, **kwargs):
        frame, boxes, scores, labels = self.inputs(data_sample)
        valid = scores > self.obj_score_thr
        boxes, scores, labels = boxes[valid], scores[valid], labels[valid]
        embeds = None
        if self.with_reid:
            if self.reid.get('img_norm_cfg'):
                raise NotImplementedError('MOT17 uses the detector-normalized image for ReID')
            crops = self.crop_imgs(img, data_sample.metainfo, boxes, rescale)
            embeds = (model.reid(crops, mode='tensor').numpy() if len(boxes)
                      else np.zeros((0, model.reid.head.out_channels), np.float32))
        if self.empty or not len(boxes):
            ids = self.new_ids(len(boxes))
        else:
            ids = np.full(len(boxes), -1, np.int64)
            measurements = xyxy_to_cxcyah(boxes)
            costs = []
            for track in self.tracks.values():
                track.mean, track.covariance = self.kf.predict(track.mean, track.covariance)
                costs.append(self.kf.gating_distance(track.mean, track.covariance,
                                                     measurements, self.kf.center_only))
            costs = np.stack(costs)
            costs[costs > self.kf.gating_threshold] = np.nan
            active = self.confirmed_ids
            if self.with_reid and active:
                features = []
                for identity in active:
                    history = self.tracks[identity].embeds
                    if self.reid.get('num_samples') is None:
                        features.append(jt.array(history[-1]))
                    else:
                        features.append(jt.array(np.stack(history)).mean(0))
                features = jt.stack(features)
                distances = jt.norm(features[:, None, :] - jt.array(embeds)[None, :, :],
                                    p=2, dim=2).numpy()
                track_labels = np.array([self.tracks[i].label for i in active])
                distances += (labels[None, :] != track_labels[:, None]).astype(np.float32) * 1e6
                gate = costs[[self.ids.index(i) for i in active]]
                distances[~np.isfinite(gate)] = np.nan
                rows, cols = linear_sum_assignment(distances)
                for r, c in zip(rows, cols):
                    if np.isfinite(distances[r, c]) and distances[r, c] <= self.reid['match_score_thr']:
                        ids[c] = active[r]
            active = [i for i in self.ids if i not in ids and
                      self.tracks[i].frame_id == frame - 1]
            if active:
                detections = np.flatnonzero(ids == -1)
                ious = bbox_overlaps(np.stack([self.tracks[i].bbox for i in active]),
                                     boxes[detections])
                track_labels = np.array([self.tracks[i].label for i in active])
                distances = 1 - ious + (labels[None, detections] != track_labels[:, None]).astype(np.float32) * 1e6
                rows, cols = linear_sum_assignment(distances)
                for r, c in zip(rows, cols):
                    if distances[r, c] < 1 - self.match_iou_thr:
                        ids[detections[c]] = active[r]
            new = ids == -1
            ids[new] = self.new_ids(int(new.sum()))
        self.update(ids, boxes, scores, labels, frame, embeds)
        return self.output(boxes, scores, labels, ids)
