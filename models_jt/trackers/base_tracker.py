# Copyright (c) OpenMMLab. All rights reserved.
# Jittor adaptation of GrokDet's tracking state and geometry.
from dataclasses import dataclass, field

import jittor as jt
import numpy as np
from mmengine.structures import InstanceData

from utils.builder import build_taskutils
from ..ops.boxes import (as_numpy, bbox_cxcyah_to_xyxy as cxcyah_to_xyxy,
                         bbox_overlaps_jt as bbox_overlaps,
                         bbox_xyxy_to_cxcyah as xyxy_to_cxcyah)


@dataclass
class Track:
    bbox: np.ndarray
    label: int
    score: float
    frame_id: int
    mean: np.ndarray
    covariance: np.ndarray
    tentative: bool
    hits: int = 1
    embeds: list = field(default_factory=list)


class BaseTracker:
    def __init__(self, motion=None, num_frames_retain=10, momentums=None):
        if momentums:
            raise NotImplementedError('Nonempty momentum buffers are not part of the MOT17 port')
        motion_cfg = dict(motion or {})
        motion_cfg.setdefault('type', 'KalmanFilter')
        self.kf = self.motion = build_taskutils(motion_cfg)
        self.num_frames_retain = num_frames_retain
        self.reset()

    def reset(self):
        self.tracks = {}
        self.num_tracks = 0

    @property
    def ids(self):
        return list(self.tracks)

    @property
    def empty(self):
        return not self.tracks

    @property
    def confirmed_ids(self):
        return [i for i, track in self.tracks.items() if not track.tentative]

    @property
    def unconfirmed_ids(self):
        return [i for i, track in self.tracks.items() if track.tentative]

    def new_ids(self, count):
        ids = np.arange(self.num_tracks, self.num_tracks + count, dtype=np.int64)
        self.num_tracks += count
        return ids

    def update(self, ids, bboxes, scores, labels, frame_id, embeds=None):
        for k, identity in enumerate(ids):
            identity = int(identity)
            measurement = xyxy_to_cxcyah(bboxes[k])
            if identity in self.tracks:
                track = self.tracks[identity]
                track.mean, track.covariance = self.kf.update(
                    track.mean, track.covariance, measurement)
                track.bbox, track.score = bboxes[k].copy(), float(scores[k])
                assert track.label == int(labels[k])
                track.frame_id = frame_id
                track.hits += 1
                if track.hits >= self.num_tentatives:
                    track.tentative = False
            else:
                mean, covariance = self.kf.initiate(measurement)
                track = Track(bboxes[k].copy(), int(labels[k]), float(scores[k]),
                              frame_id, mean, covariance,
                              not (self.confirm_first_frame and frame_id == 0))
                self.tracks[identity] = track
            if embeds is not None:
                track.embeds.append(embeds[k].copy())
                keep = self.reid.get('num_samples')
                if keep:
                    track.embeds = track.embeds[-keep:]
        for identity, track in list(self.tracks.items()):
            if (frame_id - track.frame_id >= self.num_frames_retain or
                    (track.tentative and track.frame_id != frame_id)):
                del self.tracks[identity]

    def output(self, bboxes, scores, labels, ids):
        return InstanceData(bboxes=jt.array(bboxes).float32(),
                            scores=jt.array(scores).float32(),
                            labels=jt.array(labels).int64(),
                            instances_id=jt.array(ids).int64())

    def inputs(self, data_sample):
        frame = int(data_sample.metainfo.get('frame_id', -1))
        if frame < 0:
            raise ValueError('Tracking requires a nonnegative frame_id')
        if frame == 0:
            self.reset()
        pred = data_sample.pred_instances
        return (frame, as_numpy(pred.bboxes).astype(np.float32, copy=False),
                as_numpy(pred.scores).astype(np.float32, copy=False),
                as_numpy(pred.labels).astype(np.int64, copy=False))
