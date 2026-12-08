"""Training regressions. Run with GROKDET_BACKEND=jittor python -m pytest."""
import copy
from types import SimpleNamespace

import numpy as np
import pytest

jt = pytest.importorskip('jittor')
from backends.jittor_backend import JtBaseModel, load_checkpoint
from mmengine.logging import MessageHub
from mmengine.structures import InstanceData
from structures import DetDataSample, ReIDDataSample
from utils.builder import build_head, build_model, build_reid_head, build_transform
from models_jt.data_preprocessors import BatchSyncRandomResize, TrackDataPreprocessor
from runtime.task_hooks.jittor_hooks import EMAHook


class TinyModel(JtBaseModel):

    def __init__(self, init_cfg=None):
        super().__init__(init_cfg=init_cfg)
        self.linear = jt.nn.Linear(2, 1)


def det_sample(boxes=()):
    boxes = np.asarray(boxes, np.float32).reshape(-1, 4)
    return DetDataSample(
        metainfo=dict(img_shape=(32, 64), pad_shape=(32, 64)),
        gt_instances=InstanceData(bboxes=boxes,
                                  labels=np.zeros(len(boxes), np.int64)),
        ignored_instances=InstanceData(bboxes=boxes.copy(),
                                       labels=np.zeros(len(boxes), np.int64)))


def test_pretrained_init_and_native_pth_resume(tmp_path):
    source = TinyModel()
    source.linear.weight.assign(jt.array([[2., 3.]]))
    native = tmp_path / 'model.pkl'
    jt.save(dict(state_dict=source.state_dict()), str(native))
    renamed = tmp_path / 'model.pth'
    native.rename(renamed)
    restored = TinyModel(
        dict(type='Pretrained', checkpoint=str(renamed), strict=True))
    restored.init_weights()
    np.testing.assert_array_equal(restored.linear.weight.numpy(), [[2., 3.]])
    assert restored.load_report['missing'] == []
    broken = tmp_path / 'broken.pkl'
    jt.save(dict(state_dict={'unknown': np.zeros(1)}), str(broken))
    with pytest.raises(RuntimeError, match='No compatible'):
        load_checkpoint(restored, str(broken))


def test_parent_checkpoint_initializes_new_yolox_classes(tmp_path):
    model_cfg = dict(type='YOLOX',
                     backbone=dict(type='CSPDarknet',
                                   deepen_factor=.1,
                                   widen_factor=.125),
                     neck=dict(type='YOLOXPAFPN',
                               in_channels=[32, 64, 128],
                               out_channels=16,
                               num_csp_blocks=1),
                     bbox_head=dict(type='YOLOXHead',
                                    num_classes=2,
                                    in_channels=16,
                                    feat_channels=16))
    source = build_model(model_cfg)
    checkpoint = tmp_path / 'pretrained.pkl'
    jt.save(dict(state_dict=source.state_dict()), str(checkpoint))
    model_cfg['bbox_head']['num_classes'] = 1
    model_cfg['init_cfg'] = dict(type='Pretrained', checkpoint=str(checkpoint))
    restored = build_model(model_cfg)
    with pytest.warns(UserWarning, match='incompatible'):
        restored.init_weights()
    for layer in restored.bbox_head.multi_level_conv_cls:
        np.testing.assert_allclose(layer.bias.numpy(), -np.log(99), atol=1e-6)


def test_track_training_resize_boxes_and_resume_state():
    hub = MessageHub.get_instance('resize-test')
    hub.update_info('iter', 0)
    preprocessor = TrackDataPreprocessor(use_det_processor=True,
                                         batch_augments=[
                                             dict(type='BatchSyncRandomResize',
                                                  random_size_range=(64, 64),
                                                  interval=1)
                                         ])
    inputs = np.zeros((3, 32, 64), np.uint8)
    preprocessor(dict(inputs=[inputs],
                      data_samples=[det_sample([[2, 4, 20, 24]])]),
                 training=True)
    saved = copy.deepcopy(hub.state_dict())
    MessageHub.get_instance('resize-resumed').load_state_dict(saved)
    resumed = BatchSyncRandomResize((64, 64), interval=1)
    image, samples = resumed(jt.array(inputs[None]),
                             [det_sample([[2, 4, 20, 24]])])
    assert tuple(image.shape) == (1, 3, 64, 128)
    assert samples[0].batch_input_shape == (64, 128)
    for name in ('gt_instances', 'ignored_instances'):
        np.testing.assert_array_equal(samples[0].get(name).bboxes,
                                      [[4, 8, 40, 48]])


def test_ema_checkpoint_restores_raw_weights_and_steps():
    model = TinyModel()
    runner = SimpleNamespace(model=model, iter=0, epoch=0, _resume=False)
    hook = EMAHook(ema_type='ExponentialMovingAverage', momentum=.25)
    hook.before_run(runner)
    model.linear.weight.assign(jt.ones((1, 2)))
    hook.after_train_iter(runner, 0)
    runner.iter = 1
    model.linear.weight.assign(jt.ones((1, 2)) * 5)
    hook.after_train_iter(runner, 1)
    checkpoint = {}
    hook.before_save_checkpoint(runner, checkpoint)
    np.testing.assert_allclose(checkpoint['state_dict']['linear.weight'],
                               [[2., 2.]])
    np.testing.assert_allclose(
        checkpoint['ema_state_dict']['module.linear.weight'], [[5., 5.]])
    restored = TinyModel()
    restored.load_parameters(checkpoint['state_dict'])
    resumed = SimpleNamespace(model=restored, iter=2, epoch=1, _resume=True)
    resume_hook = EMAHook(ema_type='ExponentialMovingAverage', momentum=.25)
    resume_hook.before_run(resumed)
    resume_hook.after_load_checkpoint(resumed, checkpoint)
    assert resume_hook.steps == 2
    np.testing.assert_allclose(restored.linear.weight.numpy(), [[5., 5.]])
    resume_hook.before_val_epoch(resumed)
    np.testing.assert_allclose(restored.linear.weight.numpy(), [[2., 2.]])
    resume_hook.after_val_epoch(resumed)
    np.testing.assert_allclose(restored.linear.weight.numpy(), [[5., 5.]])
    for current, current_runner, current_hook in ((model, runner, hook),
                                                  (restored, resumed,
                                                   resume_hook)):
        current.linear.weight.assign(jt.ones((1, 2)) * 9)
        current_hook.after_train_iter(current_runner, 2)
    np.testing.assert_array_equal(hook._ema['linear.weight'].numpy(),
                                  resume_hook._ema['linear.weight'].numpy())


def test_yolox_empty_and_positive_gt_backward():
    head = build_head(
        dict(type='YOLOXHead',
             num_classes=2,
             in_channels=8,
             feat_channels=8,
             strides=(8, ),
             train_cfg=dict(assigner=dict(type='SimOTAAssigner'))))
    head.use_l1 = True
    for boxes in ((), [[4, 4, 20, 28]]):
        levels = ([jt.zeros((1, 2, 4, 8))], [jt.zeros(
            (1, 4, 4, 8))], [jt.zeros((1, 1, 4, 8))])
        losses = head.loss(levels, [det_sample(boxes)])
        assert all(
            np.isfinite(value.numpy()).all() for value in losses.values())
        grads = jt.grad(sum(losses.values()), [group[0] for group in levels])
        assert all(np.isfinite(grad.numpy()).all() for grad in grads)
        assert np.abs(grads[-1].numpy()).sum() > 0
        if not boxes:
            assert losses['loss_cls'].item() == losses['loss_bbox'].item(
            ) == losses['loss_l1'].item() == 0
        else:
            assert losses['loss_bbox'].item() > 0


def test_reid_training_updates_classifier_and_projection():
    head = build_reid_head(
        dict(type='LinearReIDHead',
             num_fcs=0,
             in_channels=4,
             out_channels=3,
             num_classes=2,
             loss_cls=dict(type='CrossEntropyLoss'),
             loss_triplet=dict(type='TripletLoss', margin=.3)))
    head.init_weights()
    features = jt.array(
        np.random.RandomState(3).normal(size=(4, 4)).astype(np.float32))
    labels = [ReIDDataSample().set_gt_label(i) for i in [0, 0, 1, 1]]
    old = {
        name: param.numpy().copy()
        for name, param in head.state_dict().items()
    }
    losses = head.loss((features, ), labels)
    jt.optim.SGD(head.parameters(),
                 lr=.01).step(losses['ce_loss'] + losses['triplet_loss'])
    for name in ('fc_out.weight', 'classifier.weight'):
        assert np.max(np.abs(head.state_dict()[name].numpy() - old[name])) > 0


def test_crop_preserves_unclipped_intersection_and_aligned_annotations():
    results = dict(img=np.zeros((10, 20, 3), np.uint8),
                   gt_bboxes=np.array([[-3, -2, 5, 6], [22, 4, 25, 8]],
                                      np.float32),
                   gt_bboxes_labels=np.array([7, 8]),
                   gt_ignore_flags=np.array([False, True]),
                   gt_instances_ids=np.array([10, 20]))
    cropped = build_transform(
        dict(type='RandomCrop', crop_size=(10, 20),
             bbox_clip_border=False))(results)
    assert cropped['img'].shape[:2] == (10, 20)
    np.testing.assert_array_equal(cropped['gt_bboxes'], [[-3, -2, 5, 6]])
    np.testing.assert_array_equal(cropped['gt_instances_ids'], [10])
