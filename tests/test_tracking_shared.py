"""Shared data contracts plus independent Torch checkpoint reader fixtures."""
import numpy as np
import pytest

from evaluation.metrics.reid_metric import ReIDMetrics
from structures import ReIDDataSample
from datasets.dataset_wrappers import MultiImageMixDataset
from mmengine.dataset import BaseDataset


def test_reid_numpy_labels_scores_and_small_gallery():
    sample = ReIDDataSample().set_gt_label(np.array([1, 2]))
    sample.set_gt_score(np.array([.1, .9]))
    assert tuple(sample.gt_label.label.shape) == (2, )
    metric = ReIDMetrics(metric=['mAP', 'CMC'],
                         metric_options=dict(rank_list=[1, 5], max_rank=5))
    samples = [
        dict(pred_feature=np.array(feature, np.float32),
             gt_label=dict(label=np.array([label])))
        for feature, label in [([0, 0], 0), ([0, 0], 0), ([9, 9],
                                                          1), ([9, 9], 1)]
    ]
    metric.process({}, samples)
    scores = metric.compute_metrics(metric.results)
    assert scores['mAP'] == 1 and scores['R1'] == 1 and scores['R5'] == 1


def test_mix_dataset_accepts_built_pipeline_and_skip_keys():

    class AddValue:

        def __call__(self, data):
            data['value'] += 1
            return data

    class TinyDataset(BaseDataset):

        def load_data_list(self):
            return [dict(value=1)]

    dataset = MultiImageMixDataset(TinyDataset(), [AddValue()])
    assert dataset[0]['value'] == 2
    dataset.update_skip_type_keys(['AddValue'])
    assert dataset[0]['value'] == 1


def test_mot_format_only_numpy_and_repeated_evaluation(tmp_path, monkeypatch):
    from evaluation.metrics import mot_challenge_metric as module
    from mmengine.structures import InstanceData
    from structures import DetDataSample
    monkeypatch.setattr(module, 'trackeval', None)
    metric = module.MOTChallengeMetric(
        format_only=True, outfile_prefix=str(tmp_path / 'predictions'))
    for epoch in range(2):
        for frame in range(2):
            sample = DetDataSample(metainfo=dict(
                img_path=f'/dataset/sequence/img1/{frame}.jpg', frame_id=frame),
                pred_track_instances=InstanceData(
                    bboxes=np.array([[2., 3., 12., 23.]], np.float32),
                    scores=np.array([.9], np.float32),
                    instances_id=np.array([epoch], np.int64)))
            metric.process_image([sample], 2)
        assert metric.evaluate(2) == {}
        assert not metric.seq_info
        rows = np.loadtxt(tmp_path / 'predictions/default-tracker/sequence.txt', delimiter=',')
        np.testing.assert_array_equal(rows[:, 1], [epoch, epoch])
        np.testing.assert_array_equal(rows[:, 4:6], [[10, 20], [10, 20]])


@pytest.mark.parametrize('zip_format', [False, True])
def test_torch_checkpoint_storage_layout_and_nested_metadata(
        tmp_path, zip_format):
    torch = pytest.importorskip('torch')
    from backends.torch_checkpoint import load_torch_checkpoint
    data = torch.arange(30, dtype=torch.float32).reshape(5, 6)
    tensors = dict(weight=data[1:4, 1:5].t(),
                   scalar=torch.tensor(7),
                   bf16=data.to(torch.bfloat16)[::2, ::2],
                   empty=torch.empty((0, 4)))
    path = tmp_path / 'torch.pth'
    torch.save(dict(meta={'epoch': 3}, state_dict=tensors),
               path,
               _use_new_zipfile_serialization=zip_format)
    restored = load_torch_checkpoint(path, zip_format=zip_format)
    assert restored['meta'] == {'epoch': 3}
    for name, expected in tensors.items():
        np.testing.assert_array_equal(restored['state_dict'][name],
                                      expected.float().numpy())
