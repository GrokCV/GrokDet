"""Behavioral regressions for the native Jittor MOT migration (no torch)."""
from types import SimpleNamespace

import jittor as jt
import motmetrics
import numpy as np
import pytest

from mmengine.structures import InstanceData
from structures import DetDataSample, TrackDataSample
from utils.builder import build_model, build_tracker

motmetrics.lap.default_solver = 'scipy'


def sample(frame, boxes=(), scores=(), labels=None):
    n = len(boxes)
    return DetDataSample(
        metainfo=dict(frame_id=frame, img_shape=(32, 32), scale_factor=(1., 1.)),
        pred_instances=InstanceData(
            bboxes=jt.array(np.asarray(boxes, np.float32).reshape(-1, 4)),
            scores=jt.array(np.asarray(scores, np.float32)),
            labels=jt.array(np.zeros(n, np.int64) if labels is None else np.asarray(labels, np.int64))))


def ids(result):
    return result.instances_id.numpy().tolist()


@pytest.mark.parametrize('kind', ['SORTTracker', 'ByteTracker'])
def test_category_isolation_and_sequence_reset(kind):
    tracker = build_tracker(dict(type=kind, motion=dict(type='KalmanFilter'),
                                **(dict(reid=None, obj_score_thr=.5, match_iou_thr=.5)
                                   if kind == 'SORTTracker' else {})))
    box = [[1, 1, 11, 21]]
    assert ids(tracker.track(data_sample=sample(0, box, [.9], [0]))) == [0]
    assert ids(tracker.track(data_sample=sample(1, box, [.9], [1]))) == [1]
    assert ids(tracker.track(data_sample=sample(2))) == []
    assert ids(tracker.track(data_sample=sample(0, box, [.9], [0]))) == [0]


def test_byte_low_score_continuation_empty_frame_recovery_and_threshold():
    tracker = build_tracker(dict(type='ByteTracker'))
    box = [[1, 1, 11, 21]]
    assert ids(tracker.track(sample(0, box, [.3]))) == []
    assert ids(tracker.track(sample(0, box, [.7]))) == []
    assert ids(tracker.track(sample(0, box, [.9]))) == [0]
    assert ids(tracker.track(sample(1, box, [.3]))) == [0]
    assert ids(tracker.track(sample(2))) == []
    assert ids(tracker.track(sample(3, box, [.9]))) == [0]


def test_deepsort_appearance_controls_ambiguous_association():
    tracker = build_tracker(dict(type='SORTTracker', obj_score_thr=.5, match_iou_thr=.5,
                                num_tentatives=2, num_frames_retain=100,
                                reid=dict(num_samples=10, img_scale=(256, 128), match_score_thr=2.)))
    class ReID:
        head = SimpleNamespace(out_channels=2)
        features = [[0., 0.], [3., 3.]]
        def __call__(self, crops, mode):
            return jt.array(self.features)
    model = SimpleNamespace(reid=ReID())
    image = jt.zeros((1, 3, 32, 32))
    boxes = [[1, 1, 11, 21], [1, 1, 11, 21]]
    for frame in range(2):
        assert ids(tracker.track(model, image, sample(frame, boxes, [.9, .9]))) == [0, 1]
    model.reid.features = [[3., 3.], [0., 0.]]
    assert ids(tracker.track(model, image, sample(2, boxes, [.9, .9]))) == [1, 0]
    assert ids(tracker.track(model, image, sample(3))) == []
    assert ids(tracker.track(model, image, sample(4, boxes, [.9, .9]))) == [1, 0]


def test_model_test_step_uses_registered_jittor_components():
    model = build_model(dict(type='ByteTrack', detector=None,
                             data_preprocessor=dict(type='TrackDataPreprocessor', pad_size_divisor=32),
                             tracker=dict(type='ByteTracker')))
    track = TrackDataSample()
    track.video_data_samples = [sample(0, [[1, 1, 11, 21]], [.9])]
    with jt.no_grad():
        result = model.test_step(dict(inputs=[np.zeros((1, 3, 32, 32), np.uint8)],
                                     data_samples=[track]))
    assert ids(result[0][0].pred_track_instances) == [0]
    assert isinstance(result[0][0].pred_track_instances.bboxes, jt.Var)


def test_crop_matches_independent_torch_reference():
    from pathlib import Path
    fixture = Path(__file__).parent / 'fixtures/crop_reference.npz'
    data = np.load(fixture)
    tracker = build_tracker(dict(type='SORTTracker', reid=dict(img_scale=(256, 128))))
    crops = tracker.crop_imgs(jt.array(data['image']),
                              dict(img_shape=(33, 47), scale_factor=(.7, .9)),
                              data['boxes'], rescale=True).numpy()
    np.testing.assert_allclose(crops, data['expected'], atol=8e-5, rtol=1e-5)
