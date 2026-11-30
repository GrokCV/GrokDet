"""Export PyTorch training-target references, then verify the Jittor port.

Run in two separate environments with ``export`` and ``check`` respectively.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def export(path):
    import torch
    from mmengine.structures import InstanceData
    from models.task_modules.assigners.max_iou_assigner import MaxIoUAssigner
    from models.task_modules.coders.delta_xywh_bbox_coder import DeltaXYWHBBoxCoder
    from structures.mask import BitmapMasks

    rng = np.random.default_rng(2026)
    start = rng.uniform(0, 50, (300, 2))
    boxes = np.concatenate((start, start + rng.uniform(1, 30, (300, 2))), axis=1).astype(np.float32)
    targets = boxes[[2, 10, 50, 100, 200]].copy()
    settings = [dict(pos_iou_thr=0.5, neg_iou_thr=0.4, min_pos_iou=0., gt_max_assign_all=False),
                dict(pos_iou_thr=0.7, neg_iou_thr=0.3, min_pos_iou=0.3),
                dict(pos_iou_thr=0.5, neg_iou_thr=(0., 0.5), min_pos_iou=0.5, match_low_quality=False)]
    rows = dict(boxes=boxes, targets=targets, assigner_configs=np.array(json.dumps(settings)))
    for index, cfg in enumerate(settings):
        result = MaxIoUAssigner(**cfg).assign(
            InstanceData(priors=torch.from_numpy(boxes)),
            InstanceData(bboxes=torch.from_numpy(targets), labels=torch.arange(len(targets))))
        rows[f'assign_{index}'] = result.gt_inds.numpy()
    for index, stds in enumerate([(1., 1., 1., 1.), (0.1, 0.1, 0.2, 0.2)]):
        rows[f'encoded_{index}'] = DeltaXYWHBBoxCoder(target_stds=stds).encode(
            torch.from_numpy(boxes[:5]), torch.from_numpy(targets)).numpy()
    masks = np.zeros((5, 63, 79), np.uint8)
    for index in range(5):
        masks[index, 3 + index:50 - index, 8 + index:67 - index] = 1
    rois = boxes[:64]
    matched = np.arange(len(rois)) % len(masks)
    rows.update(masks=masks, rois=rois, matched=matched)
    for size in (14, 28):
        rows[f'mask_{size}'] = BitmapMasks(masks, 63, 79).crop_and_resize(
            rois, (size, size), matched, device='cpu').to_ndarray().astype(np.float32)
    probability = torch.tensor([0., 1., 0.2, 0.9, 1e-8, 1 - 1e-7], requires_grad=True)
    truth = torch.tensor([1., 0., 1., 0., 0., 1.])
    bce = torch.nn.functional.binary_cross_entropy(probability, truth, reduction='none')
    bce.sum().backward()
    rows.update(probability=probability.detach().numpy(), truth=truth.numpy(),
                bce=bce.detach().numpy(), bce_gradient=probability.grad.numpy())
    prediction = torch.from_numpy(rng.normal(size=(17, 4)).astype(np.float32)).requires_grad_()
    regression_target = torch.from_numpy(rng.normal(size=(17, 4)).astype(np.float32))
    regression = torch.nn.functional.smooth_l1_loss(prediction, regression_target,
                                                    reduction='sum', beta=0.5) * 1.5 / 23
    regression.backward()
    rows.update(regression_prediction=prediction.detach().numpy(), regression_target=regression_target.numpy(),
                regression_loss=regression.detach().numpy(), regression_gradient=prediction.grad.numpy())
    np.savez_compressed(path, **rows)
    print('PYTORCH_REFERENCES_EXPORTED', path)


def check(path):
    import jittor as jt
    from models_jt.losses.segmentation_training import (
        _ProbabilityBCE, assign_boxes, crop_mask_targets, encode_boxes, regression_loss, sample_indices)

    rows = np.load(path)
    results = {}

    def compare(name, actual, expected, atol=0, rtol=0):
        np.testing.assert_allclose(actual, expected, atol=atol, rtol=rtol)
        results[name] = float(np.max(np.abs(actual - expected))) if np.size(actual) else 0.

    for index, cfg in enumerate(json.loads(str(rows['assigner_configs']))):
        compare(f'assign_{index}', assign_boxes(rows['boxes'], rows['targets'], cfg), rows[f'assign_{index}'])
    for index, stds in enumerate([(1., 1., 1., 1.), (0.1, 0.1, 0.2, 0.2)]):
        compare(f'encoded_{index}', encode_boxes(rows['boxes'][:5], rows['targets'], (0, 0, 0, 0), stds),
                rows[f'encoded_{index}'], atol=1e-5, rtol=1e-6)
    for size in (14, 28):
        compare(f'mask_{size}', crop_mask_targets(rows['masks'], rows['rois'], rows['matched'], size), rows[f'mask_{size}'])
        assert crop_mask_targets(rows['masks'], rows['rois'][:0], rows['matched'][:0], size).shape == (0, size, size)
    assert np.all(assign_boxes(rows['boxes'], rows['targets'][:0], {}) == 0)
    assigned = np.concatenate((np.ones(60), np.zeros(300), -np.ones(10))).astype(np.int32)
    pos, neg = sample_indices(assigned, dict(type='RandomSampler', num=128, pos_fraction=0.25, neg_pos_ub=-1))
    assert len(pos) == len(set(pos)) == 32 and len(neg) == len(set(neg)) == 96
    assert np.all(assigned[pos] > 0) and np.all(assigned[neg] == 0)
    probability = jt.array(rows['probability'])
    loss = _ProbabilityBCE.apply(probability, jt.array(rows['truth']).stop_grad())
    compare('bce', loss.numpy(), rows['bce'], atol=1e-5)
    compare('bce_gradient', jt.grad(loss.sum(), probability).numpy(), rows['bce_gradient'], atol=1e-6, rtol=1e-6)
    prediction = jt.array(rows['regression_prediction'])
    regression = regression_loss(prediction, rows['regression_target'],
                                 dict(type='SmoothL1Loss', beta=0.5, loss_weight=1.5), 23)
    compare('regression', regression.numpy().reshape(()), rows['regression_loss'], atol=1e-6)
    compare('regression_gradient', jt.grad(regression, prediction).numpy(), rows['regression_gradient'], atol=1e-6)
    output = path.with_suffix('.comparison.json')
    output.write_text(json.dumps(dict(passed=True, maximum_absolute_errors=results,
                                      empty_targets=True, sampler=True), indent=2))
    print('TRAINING_TARGETS_AND_LOSS_GRADIENTS_MATCH', results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['export', 'check'])
    parser.add_argument('path', type=Path)
    args = parser.parse_args()
    (export if args.mode == 'export' else check)(args.path)
