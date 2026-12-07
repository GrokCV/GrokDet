# Copyright (c) OpenMMLab. All rights reserved.
"""Native Jittor ByteTrack model matching ``models/mot/bytetrack.py``."""

from typing import Optional

from utils.builder import build_detector, build_tracker
from .base import BaseMOTModel


class ByteTrack(BaseMOTModel):
    """ByteTrack: Multi-Object Tracking by Associating Every Detection Box.

    Supports both end-to-end detection (with a native Jittor ``detector``)
    and cached-detection replay (``detector=None``).
    """

    def __init__(self,
                 detector: Optional[dict] = None,
                 tracker: Optional[dict] = None,
                 data_preprocessor=None,
                 init_cfg=None) -> None:
        super().__init__(data_preprocessor=data_preprocessor, init_cfg=init_cfg)
        self.detector = build_detector(detector) if detector is not None else None
        self.tracker = build_tracker(tracker) if tracker is not None else None

    def loss(self, inputs, data_samples, **kwargs) -> dict:
        if not self.with_detector:
            raise NotImplementedError('ByteTrack training requires a detector.')
        return self.detector(inputs, data_samples, mode='loss', **kwargs)

    def predict(self, inputs, data_samples, **kwargs):
        if inputs.ndim != 5 or inputs.shape[0] != 1 or len(data_samples) != 1:
            raise ValueError('MOT inference requires N=1 and N,T,C,H,W inputs')
        track_data_sample = data_samples[0]
        video_len = len(track_data_sample)
        for frame_id in range(video_len):
            img_data_sample = track_data_sample[frame_id]
            single_img = inputs[:, frame_id]
            if self.with_detector:
                det_results = self.detector(single_img, [img_data_sample], mode='predict')
                img_data_sample.pred_instances = det_results[0].pred_instances
            elif 'pred_instances' not in img_data_sample:
                raise ValueError('Cached detection mode requires frame.pred_instances')
            img_data_sample.pred_track_instances = self.tracker.track(
                data_sample=img_data_sample, **kwargs)
        return [track_data_sample]
