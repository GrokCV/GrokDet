# Copyright (c) OpenMMLab. All rights reserved.
# Native Jittor port of GrokDet / MMDetection ByteTracker.
try:
    import lap
except ImportError:
    lap = None
import numpy as np

from .base_tracker import BaseTracker, bbox_overlaps, cxcyah_to_xyxy


class ByteTracker(BaseTracker):
    confirm_first_frame = True

    def __init__(self, obj_score_thrs=None, init_track_thr=0.7,
                 weight_iou_with_det_scores=True, match_iou_thrs=None,
                 num_tentatives=3, **kwargs):
        if lap is None:
            raise RuntimeError(
                'lap is not installed; install it with: pip install lap')
        super().__init__(**kwargs)
        self.obj_score_thrs = obj_score_thrs or dict(high=.6, low=.1)
        self.init_track_thr = init_track_thr
        self.weight_iou_with_det_scores = weight_iou_with_det_scores
        self.match_iou_thrs = match_iou_thrs or dict(high=.1, low=.5, tentative=.3)
        self.num_tentatives = num_tentatives

    def assign_ids(self, ids, boxes, labels, scores, weighted=False, threshold=.5):
        track_boxes = np.asarray([self.tracks[i].mean[:4] for i in ids],
                                 dtype=np.float32).reshape(-1, 4)
        ious = bbox_overlaps(cxcyah_to_xyxy(track_boxes), boxes)
        if weighted:
            ious *= scores
        track_labels = np.asarray([self.tracks[i].label for i in ids])
        # Keep float32 like the reference tensor cost matrix.
        category_cost = ((labels[None, :] != track_labels[:, None]).astype(np.float32) * 1e6)
        distances = 1 - ious + category_cost
        if distances.size:
            _, rows, cols = lap.lapjv(distances, extend_cost=True, cost_limit=1 - threshold)
        else:
            rows, cols = np.full(len(ids), -1, np.int32), np.full(len(boxes), -1, np.int32)
        return rows, cols

    def track(self, data_sample, **kwargs):
        frame, boxes, scores, labels = self.inputs(data_sample)
        if self.empty or not len(boxes):
            valid = scores > self.init_track_thr
            boxes, scores, labels = boxes[valid], scores[valid], labels[valid]
            ids = self.new_ids(len(boxes))
        else:
            first = np.flatnonzero(scores > self.obj_score_thrs['high'])
            second = np.flatnonzero((scores <= self.obj_score_thrs['high']) &
                                    (scores > self.obj_score_thrs['low']))
            confirmed, tentative = self.confirmed_ids, self.unconfirmed_ids
            for identity in confirmed:
                track = self.tracks[identity]
                if track.frame_id != frame - 1:
                    track.mean[7] = 0
                track.mean, track.covariance = self.kf.predict(track.mean, track.covariance)
            rows, cols = self.assign_ids(confirmed, boxes[first], labels[first], scores[first],
                                         self.weight_iou_with_det_scores, self.match_iou_thrs['high'])
            first_ids = np.full(len(first), -1, np.int64)
            valid = cols >= 0
            first_ids[valid] = np.asarray(confirmed, np.int64)[cols[valid]]
            matched, unmatched = first[valid], first[~valid]
            matched_ids, unmatched_ids = first_ids[valid], first_ids[~valid]
            _, tentative_cols = self.assign_ids(tentative, boxes[unmatched], labels[unmatched],
                                               scores[unmatched], self.weight_iou_with_det_scores,
                                               self.match_iou_thrs['tentative'])
            valid = tentative_cols >= 0
            unmatched_ids[valid] = np.asarray(tentative, np.int64)[tentative_cols[valid]]
            active = [identity for k, identity in enumerate(confirmed)
                      if rows[k] == -1 and self.tracks[identity].frame_id == frame - 1]
            _, low_cols = self.assign_ids(active, boxes[second], labels[second], scores[second],
                                         False, self.match_iou_thrs['low'])
            valid = low_cols >= 0
            low_ids = np.asarray(active, np.int64)[low_cols[valid]]
            order = np.concatenate((matched, unmatched, second[valid]))
            boxes, scores, labels = boxes[order], scores[order], labels[order]
            ids = np.concatenate((matched_ids, unmatched_ids, low_ids))
            new = ids == -1
            ids[new] = self.new_ids(int(new.sum()))
        self.update(ids, boxes, scores, labels, frame)
        return self.output(boxes, scores, labels, ids)
