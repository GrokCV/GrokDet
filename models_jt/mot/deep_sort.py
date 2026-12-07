# Copyright (c) OpenMMLab. All rights reserved.
"""Native Jittor DeepSORT / SORT model matching ``models/mot/deep_sort.py``."""

from typing import Optional

from utils.builder import build_detector, build_reid, build_tracker
from .base import BaseMOTModel


class DeepSORT(BaseMOTModel):
    """Simple online and realtime tracking with a deep association metric.

    Supports both end-to-end detection (with a native Jittor ``detector``)
    and cached-detection replay (``detector=None`` where each frame's
    ``DetDataSample`` supplies ``pred_instances``).
    """

    def __init__(self,
                 detector: Optional[dict] = None,
                 reid: Optional[dict] = None,
                 tracker: Optional[dict] = None,
                 data_preprocessor=None,
                 init_cfg=None) -> None:
        super().__init__(data_preprocessor=data_preprocessor, init_cfg=init_cfg)
        self.detector = build_detector(detector) if detector is not None else None
        self.reid = build_reid(reid) if reid is not None else None
        self.tracker = build_tracker(tracker) if tracker is not None else None
        self.preprocess_cfg = data_preprocessor

    def loss(self, inputs, data_samples, **kwargs) -> dict:
        raise NotImplementedError(
            'Please train `detector` and `reid` models firstly, then '
            'inference with SORT/DeepSORT.')

    def predict(self,
                inputs,
                data_samples,
                rescale: bool = True,
                **kwargs):
        if inputs.ndim != 5 or inputs.shape[0] != 1 or len(data_samples) != 1:
            raise ValueError('MOT inference requires N=1 and N,T,C,H,W inputs')
        track_data_sample = data_samples[0]
        video_len = len(track_data_sample)
        if video_len > 0 and track_data_sample[0].frame_id == 0:
            self.tracker.reset()

        for frame_id in range(video_len):
            img_data_sample = track_data_sample[frame_id]
            single_img = inputs[:, frame_id]
            if self.with_detector:
                det_results = self.detector(single_img, [img_data_sample], mode='predict')
                img_data_sample.pred_instances = det_results[0].pred_instances
            elif 'pred_instances' not in img_data_sample:
                raise ValueError('Cached detection mode requires frame.pred_instances')
            img_data_sample.pred_track_instances = self.tracker.track(
                model=self,
                img=single_img,
                data_sample=img_data_sample,
                data_preprocessor=self.preprocess_cfg,
                rescale=rescale,
                **kwargs)
        return [track_data_sample]
