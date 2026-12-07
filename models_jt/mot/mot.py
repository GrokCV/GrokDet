"""Native Jittor MOT models with explicit cached-detection support.

With detector=None, each DetDataSample must supply pred_instances. This mode
isolates tracking and ReID from detection. A configured detector must itself be
a native Jittor detector; PyTorch is never invoked by these models.
"""
from backends.jittor_backend import JtBaseModel
from utils.builder import build_detector, build_reid, build_tracker


class DeepSORT(JtBaseModel):
    def __init__(self, detector=None, reid=None, tracker=None,
                 data_preprocessor=None, init_cfg=None):
        super().__init__(data_preprocessor=data_preprocessor, init_cfg=init_cfg)
        self.detector = build_detector(detector) if detector is not None else None
        self.reid = build_reid(reid) if reid is not None else None
        self.tracker = build_tracker(tracker)
        self.preprocess_cfg = data_preprocessor

    def forward(self, inputs, data_samples=None, mode='tensor'):
        if mode != 'predict':
            raise NotImplementedError('SORT/DeepSORT/ByteTrack port supports inference')
        if inputs.ndim != 5 or inputs.shape[0] != 1 or len(data_samples) != 1:
            raise ValueError('MOT inference requires N=1 and N,T,C,H,W inputs')
        sequence = data_samples[0]
        for t, frame in enumerate(sequence.video_data_samples):
            image = inputs[:, t]
            if self.detector is not None:
                detections = self.detector(image, [frame], mode='predict')
                frame.pred_instances = detections[0].pred_instances
            elif 'pred_instances' not in frame:
                raise ValueError('Cached detection mode requires frame.pred_instances')
            frame.pred_track_instances = self.tracker.track(
                model=self, img=image, data_sample=frame,
                data_preprocessor=self.preprocess_cfg, rescale=True)
        return data_samples


class ByteTrack(DeepSORT):
    pass
