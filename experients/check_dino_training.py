"""Check DINO matching, attention isolation, and the training graph on a small input."""
import argparse
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ['GROKDET_BACKEND'] = 'jittor'

import jittor as jt
from models_jt.dino_training import DinoCriterion, Targets, batch_losses


def example():
    return SimpleNamespace(img_shape=(48, 64), text=('cat', 'fire hydrant', 'dog'),
                           gt_instances=SimpleNamespace(
                               labels=np.array([2, 0], dtype=np.int64),
                               bboxes=np.array([[4, 6, 23, 24], [28, 16, 55, 43]], np.float32)))


def check_targets():
    criterion = DinoCriterion({}, {}, dict(label_noise_scale=0, box_noise_scale=0))
    token_map = np.array([[0, 0, 0], [1, 0, 0], [0, .5, 0], [0, .5, 0], [0, 0, 1]], np.float32)
    for text in (None, token_map):
        target = Targets.from_sample(example(), text)
        logits = jt.array(np.zeros((2, 3 if text is None else 5), np.float32))
        boxes = jt.array(target.boxes[[1, 0]])
        assigned = criterion.match(logits, boxes, target)
        np.testing.assert_array_equal(assigned[1], [1, 0])
        result = criterion.losses(logits, boxes, target, assigned, 2)
        assert abs(result['loss_iou'].item()) < 1e-5 and result['loss_bbox'].item() == 0.
        # At zero logits p=.5, each positive contributes .25 and each
        # negative .75 times the common BCE/focal factor.
        channels = logits.shape[-1]
        expected_cls = (.25 + .75 * (channels - 1)) * np.log(2.) * .25
        np.testing.assert_allclose(result['loss_cls'].item(), expected_cls, rtol=1e-5)
        grad = jt.grad(result['loss_cls'], logits).numpy()
        assert np.all(np.isfinite(grad)) and np.linalg.norm(grad) > 0
        assert grad[0, 0 if text is None else 1] < 0 and grad[1, 2 if text is None else 4] < 0
        sample = example()
        sample.gt_instances.labels[0] = 1
        same_target = Targets.from_sample(sample, text)
        same_target.boxes[:] = same_target.boxes[0]
        scores = np.full((2, channels), -4., dtype=np.float32)
        scores[0, 0 if text is None else 1] = 4.
        scores[1, [1] if text is None else [2, 3]] = 4.
        class_match = criterion.match(jt.array(scores), jt.array(same_target.boxes), same_target)
        np.testing.assert_array_equal(class_match[1], [1, 0])
    query, refs, mask, assigned = criterion.denoising(target, jt.nn.Embedding(3, 8), 3, 2, 4)
    mask = mask.numpy()[0]
    assert query.shape == [1, 12, 8] and mask.shape == (16, 16)
    assert mask[12:, :12].all() and mask[:6, 6:12].all() and not mask[:6, :6].any()
    np.testing.assert_array_equal(assigned[0], [0, 1, 6, 7])
    np.testing.assert_allclose(refs.numpy()[0, assigned[0]], np.tile(target.boxes, (2, 1)), atol=1e-6)
    assert np.all(query.numpy()[0, [2, 5, 8, 11]] == 0)
    empty = example()
    empty.gt_instances = SimpleNamespace(labels=np.zeros(0, dtype='int64'), bboxes=np.zeros((0, 4), np.float32))
    empty_targets = Targets.from_sample(empty)
    assert criterion.batch_groups([empty]) == (0, 1, 0)
    assert criterion.batch_groups([empty, example()]) == (2, 50, 2)
    empty_match = criterion.match(logits, boxes, empty_targets)
    empty_losses = criterion.losses(logits, boxes, empty_targets, empty_match, 1.)
    assert empty_losses['loss_cls'].item() > 0
    assert empty_losses['loss_bbox'].item() == empty_losses['loss_iou'].item() == 0
    two_images = [({'d0.loss_cls': jt.array([4.]), 'd0.dn_loss_cls': jt.array([7.])}, 2),
                  ({'d0.loss_cls': jt.array([2.]), 'd0.dn_loss_cls': jt.array([5.])}, 1)]
    normalized = batch_losses(two_images, (2, 3, 4))
    assert normalized['d0.loss_cls'].item() == 2.
    assert normalized['d0.dn_loss_cls'].item() == 1.
    return {'matching': 'passed', 'contrastive_denoising': 'passed', 'focal_gradients': 'passed'}


def check_grounding_modes():
    from models_jt.backbones.grounding_swin import SwinBlock
    from models_jt.grounding_dino import FusionAttention, GroundingCore
    from models_jt.grounding_text import BertLayer

    for module in (BertLayer(), FusionAttention()):
        x = jt.ones((64, 16))
        module.train()
        assert (module.dropout(x).numpy() == 0).any()
        module.eval()
        np.testing.assert_array_equal(module.dropout(x).numpy(), x.numpy())
    swin = SwinBlock(8, 2, 0, .5)
    x = jt.ones((32, 2, 2, 8))
    swin.train()
    assert set(np.unique(swin.residual(x).numpy())) == {0., 2.}
    swin.eval()
    np.testing.assert_array_equal(swin.residual(x).numpy(), x.numpy())

    class Language(jt.nn.Module):
        def execute(self, ids, positions, allowed):
            return ids.float().unsqueeze(-1)

    class CacheProbe(GroundingCore, jt.nn.Module):
        def __init__(self):
            self._encoded_prompt = None
            self.language_model = Language()
            self.text_feat_map = jt.nn.Identity()

    model = CacheProbe().eval()
    prompt = tuple(np.ones((1, 3), dtype=np.int32) for _ in range(4))
    first = model._encode_prompt(prompt)[0]
    assert model._encode_prompt(prompt)[0] is first
    model.train()
    assert model._encoded_prompt is None
    model.eval()
    assert model._encode_prompt(prompt)[0] is not first
    return {'grounding_train_eval': 'passed', 'text_cache_invalidation': 'passed'}


def check_model(name, checkpoint, vocab):
    from mmengine.config import Config
    from utils.builder import build_model
    from eval_coco import CONFIGS
    cfg = Config.fromfile(str(ROOT / 'configs' / CONFIGS[name]))
    if name == 'grounding_dino':
        cfg.model.vocab_path = vocab
    if not checkpoint:
        cfg.model.backbone.pop('init_cfg', None)
    cfg.model.dn_cfg.group_cfg.num_dn_queries = 4
    model = build_model(cfg.model)
    if checkpoint:
        from models_jt.checkpoint import load_official
        load_official(model, checkpoint)
    else:
        model.init_weights()
    model.train()
    losses = model(jt.randn(1, 3, 48, 64), [example()], mode='loss')
    assert len(losses) == 39
    total = sum(losses.values())
    assert np.isfinite(total.item())
    probes = {'dn_embedding': model.dn_query_generator.label_embedding.weight,
              'decoder': model.decoder.layers[0].cross_attn.value_proj.weight,
              'head': model.bbox_head.reg_branches[-1][-1].weight}
    if name == 'grounding_dino':
        bert = model.language_model.language_backbone.body.model
        probes['language'] = bert.encoder.layer[0].attention.self.value.weight
        probes['vision'] = model.backbone.patch_embed.projection.weight
    else:
        probes['vision'] = model.backbone.net.layer4[0].conv1.weight
    grads = jt.grad(total, list(probes.values()))
    norms = {key: float(jt.sqrt((grad * grad).sum()).item()) for key, grad in zip(probes, grads)}
    assert all(np.isfinite(list(norms.values()))) and min(norms.values()) > 0, norms
    return dict(model=name, loss_terms=len(losses), total=total.item(), gradient_l2=norms)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=['dino', 'grounding_dino'])
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--vocab')
    parser.add_argument('--cuda', action='store_true')
    parser.add_argument('--check-modes', action='store_true', help='Check Grounding DINO dropout and text caching')
    parser.add_argument('--output', type=Path, help='Write the checks and observed gradient norms as JSON')
    args = parser.parse_args()
    jt.flags.use_cuda = int(args.cuda)
    np.random.seed(137)
    jt.set_global_seed(137)
    result = check_targets()
    if args.check_modes:
        result.update(check_grounding_modes())
    if args.model:
        result.update(check_model(args.model, args.checkpoint, args.vocab))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=2))
