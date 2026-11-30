"""Measure a real Jittor training step or verify two epochs with a fresh-process resume."""
import argparse
import collections
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

import numpy as np

from eval_coco import CONFIGS, ROOT


def save_json(path, obj):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(obj, indent=2, allow_nan=False))
    temporary.replace(path)


def digest(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def state_digest(state):
    checksum = hashlib.sha256()

    def feed(value):
        if isinstance(value, dict):
            checksum.update(b'{')
            for key in sorted(value):
                feed(key)
                feed(value[key])
            checksum.update(b'}')
        elif isinstance(value, (list, tuple)):
            checksum.update(b'[')
            for entry in value:
                feed(entry)
            checksum.update(b']')
        elif isinstance(value, np.ndarray) or hasattr(value, 'numpy'):
            array = np.asarray(value.numpy() if hasattr(value, 'numpy') else value)
            if np.issubdtype(array.dtype, np.floating) and not np.isfinite(array).all():
                raise FloatingPointError('Non-finite checkpoint tensor')
            checksum.update(json.dumps(['tensor', array.dtype.str, array.shape]).encode())
            checksum.update(np.ascontiguousarray(array).view(np.uint8).ravel())
        else:
            scalar = value.item() if isinstance(value, np.generic) else value
            checksum.update(json.dumps(scalar, allow_nan=False).encode() + b'\0')

    feed(state)
    return checksum.hexdigest()


def verify_final_inference(output):
    import jittor as jt
    from mmengine.config import Config
    import backends
    from models_jt.checkpoint import sha256
    from utils.builder import build_dataset, build_model
    jt.flags.use_cuda = 1
    report = json.loads((output / 'resume.json').read_text())
    path = output / report['checkpoint']['path']
    if sha256(path) != report['checkpoint']['sha256']:
        raise ValueError('Final checkpoint checksum differs from the digest recorded after training')
    cfg = Config.fromfile(output / 'resume_config.py')
    model = build_model(cfg.model)
    checkpoint = backends.load_checkpoint(model, str(path), strict=True)
    name = report['end_state']['parameter']
    parameter_sha = digest(model.state_dict()[name].numpy())
    if (state_digest(model.state_dict()) != report['end_state']['model_sha256']
            or state_digest(checkpoint['optim_wrapper']) != report['end_state']['optimizer_sha256']
            or checkpoint['scheduler'] != report['end_state']['scheduler']
            or parameter_sha != report['end_state']['sha256'] or checkpoint['epoch'] != 2
            or checkpoint['iter'] != report['end_state']['global_iter']):
        raise RuntimeError('Final checkpoint differs from the recorded training state')
    del checkpoint
    model.eval()
    dataset = build_dataset(cfg.val_dataloader.dataset)
    item = dataset[0]
    with jt.no_grad():
        sample = model.test_step({k: [v] for k, v in item.items()})[0]
    if int(sample.img_id) in report['image_ids']:
        raise ValueError('Validation image ID also appears in the training annotations')
    pred = sample.pred_instances
    boxes = np.asarray(pred.bboxes)
    scores = np.asarray(pred.scores)
    labels = np.asarray(pred.labels)
    count = scores.size
    if (boxes.shape != (count, 4) or labels.shape != (count,)
            or not np.isfinite(boxes).all() or not np.isfinite(scores).all()
            or np.any((scores < 0) | (scores > 1)) or np.any(boxes[:, 2:] < boxes[:, :2])
            or not np.issubdtype(labels.dtype, np.integer) or np.any((labels < 0) | (labels >= 80))):
        raise ValueError('Invalid detections returned by the final checkpoint')
    category_ids = np.asarray(dataset.cat_ids)[labels.astype(np.int64)]
    annotations = json.loads(Path(cfg.val_dataloader.dataset.ann_file).read_text())
    best_match = None
    for gt in annotations['annotations']:
        if gt['image_id'] != sample.img_id or gt.get('iscrowd') or gt.get('ignore'):
            continue
        indices = np.flatnonzero(category_ids == gt['category_id'])
        if not len(indices):
            continue
        x, y, w, h = gt['bbox']
        candidates = boxes[indices]
        overlap = (np.minimum(candidates[:, 2:], (x + w, y + h)) -
                   np.maximum(candidates[:, :2], (x, y))).clip(0).prod(axis=1)
        areas = (candidates[:, 2:] - candidates[:, :2]).prod(axis=1)
        iou = overlap / np.maximum(w * h + areas - overlap, 1e-12)
        best = int(np.argmax(iou))
        index = indices[best]
        if best_match is None or float(iou[best]) > best_match['iou']:
            best_match = dict(category_id=gt['category_id'], iou=float(iou[best]),
                              score=float(scores[index]), box_xyxy=boxes[index].tolist(), gt_box_xywh=gt['bbox'])
    save_json(output / 'readback.json', dict(
        image_id=int(sample.img_id), filename=Path(sample.img_path).name, predictions=count,
        parameter=name, parameter_sha256=parameter_sha, checkpoint_sha256=report['checkpoint']['sha256'],
        model_sha256=report['end_state']['model_sha256'], optimizer_sha256=report['end_state']['optimizer_sha256'],
        optimizer_step=report['end_state']['optimizer_step'],
        valid_boxes_and_scores=True, max_score=float(scores.max()) if count else None,
        best_correct_class_match=best_match))


class TrainingEvidence:
    """Observe the ordinary runner after CUDA synchronization, without modifying gradients."""

    def __init__(self, output, phase, annotation, warmup):
        self.output = Path(output)
        self.phase = phase
        self.expected = {v['id'] for v in json.loads(Path(annotation).read_text())['images']}
        self.warmup = warmup

    def before_train(self, runner):
        import jittor as jt
        self.jt = jt
        self.ids = []
        self.durations = []
        self.events = []
        # These head parameters receive classification gradients even without positive anchors.
        named = [(n, p) for n, p in runner.model.named_parameters() if not p.is_stop_grad()]
        groups = {id(p): (g, i) for g in runner.optim_wrapper.param_groups
                  for i, p in enumerate(g['params'])}
        suffixes = ('bbox_head.cls.bias', 'retina_cls.weight', 'fc_cls.weight',
                    'cls_branches.0.weight', 'backbone.net.layer4.2.conv3.weight')
        candidates = [(n, p) for s in suffixes for n, p in named if n.endswith(s)]
        small_biases = [(n, p) for n, p in reversed(named) if n.endswith('bias')]
        self.name, self.param = next((n, p) for n, p in candidates + small_biases + named
                                     if id(p) in groups)
        self.group, self.index = groups[id(self.param)]
        if self.phase == 'resume':
            previous = json.loads((self.output / 'epoch1.json').read_text())
            actual = self.snapshot(runner)
            actual['model_sha256'] = state_digest(runner.model.state_dict())
            actual['optimizer_sha256'] = state_digest(runner.optim_wrapper.state_dict())
            if actual != previous['end_state'] or runner.start_epoch != 1:
                raise RuntimeError(f'Restored state differs: {actual} vs {previous["end_state"]}')
            self.restore = actual

    def snapshot(self, runner):
        from runtime.checkpoint import scheduler_state_dict
        slots = {}
        for key, values in self.group.items():
            if key in ('params', 'grads') or not isinstance(values, list):
                continue
            if len(values) == len(self.group['params']) and hasattr(values[self.index], 'numpy'):
                slots[key] = digest(values[self.index].numpy())
        return dict(parameter=self.name, sha256=digest(self.param.numpy()), optimizer_slots=slots,
                    global_iter=int(runner.global_iter), lr=runner.optim_wrapper.get_lr()['lr'],
                    optimizer_step=int(runner.optim_wrapper.optimizer.n_step),
                    scheduler=scheduler_state_dict(runner.param_schedulers))

    def before_save_checkpoint(self, runner, checkpoint):
        required = ('state_dict', 'optim_wrapper', 'scheduler', 'message_hub', 'epoch', 'iter')
        if any(checkpoint.get(key) is None for key in required):
            raise RuntimeError('Incomplete training checkpoint')
        stored = digest(checkpoint['state_dict'][self.name])
        if stored != digest(self.param.numpy()):
            raise RuntimeError('Checkpoint parameter differs from the trained parameter')
        self.saved_model_sha = state_digest(checkpoint['state_dict'])
        self.saved_optimizer_sha = state_digest(checkpoint['optim_wrapper'])

    def before_train_epoch(self, runner):
        self.jt.sync_all(True)
        self.last = time.perf_counter()

    def before_train_iter(self, runner, batch_idx, data_batch):
        self.step_lrs = sorted(set(runner.optim_wrapper.get_lr()['lr']))
        if batch_idx == 0:
            self.before = self.param.numpy().copy()
        self.ids.extend(int(sample.img_id) for sample in data_batch['data_samples'])

    def after_train_iter(self, runner, batch_idx, data_batch, outputs):
        self.jt.sync_all(True)
        now = time.perf_counter()
        seconds = now - self.last
        losses = {k: float(v) for k, v in outputs.items()}
        if not all(np.isfinite(v) for v in losses.values()):
            raise FloatingPointError(f'Non-finite loss at step {batch_idx}: {losses}')
        row = dict(step=batch_idx + 1, image_ids=[int(v.img_id) for v in data_batch['data_samples']],
                   seconds=seconds, losses=losses, param_group_lrs=self.step_lrs)
        if batch_idx == 0:
            gradient = self.group['grads'][self.index].numpy()
            delta = self.param.numpy() - self.before
            grad_norm = float(np.linalg.norm(gradient.ravel().astype(np.float64)))
            delta_norm = float(np.linalg.norm(delta.ravel().astype(np.float64)))
            if not (np.isfinite(grad_norm) and np.isfinite(delta_norm)
                    and grad_norm > 0 and delta_norm > 0):
                raise RuntimeError(f'{self.name}: grad={grad_norm}, update={delta_norm}')
            row['gradient_and_update'] = dict(parameter=self.name, gradient_l2=grad_norm,
                                              update_l2=delta_norm, step=int(runner.iter) + 1)
            self.events.append(row['gradient_and_update'])
        self.durations.append(seconds)
        with (self.output / f'{self.phase}.jsonl').open('a') as stream:
            stream.write(json.dumps(row, allow_nan=False) + '\n')
        self.last = time.perf_counter()

    def after_train_epoch(self, runner):
        if collections.Counter(self.ids) != collections.Counter({i: 1 for i in self.expected}):
            raise RuntimeError('The observed image IDs differ from the requested annotations')
        timed = self.durations[self.warmup:] or self.durations
        result = dict(phase=self.phase, epoch=runner.epoch + 1, image_ids=self.ids,
                      observed_images=len(self.ids), steps=len(self.durations),
                      seconds=sum(self.durations), warmup_steps=self.warmup,
                      median_seconds_after_warmup=statistics.median(timed),
                      mean_seconds_after_warmup=statistics.mean(timed),
                      gradients_and_updates=self.events, end_state=self.snapshot(runner))
        if self.phase == 'resume':
            result['restored_start_state'] = self.restore
        if self.phase != 'benchmark':
            result['end_state']['model_sha256'] = self.saved_model_sha
            result['end_state']['optimizer_sha256'] = self.saved_optimizer_sha
        save_json(self.output / f'{self.phase}.json', result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', choices=CONFIGS)
    parser.add_argument('--mode', choices=['benchmark', 'two-epochs', 'epoch1', 'resume', 'readback'], required=True)
    parser.add_argument('--coco-root', type=Path, required=True)
    parser.add_argument('--train-ann', type=Path, required=True, help='Relative to COCO root or absolute')
    parser.add_argument('--val-ann', type=Path, default=Path('annotations/instances_val2017.json'))
    parser.add_argument('--checkpoint', type=Path, required=True, help='Official MMDetection detector weights')
    parser.add_argument('--vocab', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--size', type=int, nargs=2, default=(320, 256), metavar=('WIDTH', 'HEIGHT'))
    parser.add_argument('--benchmark-images', type=int, default=8)
    parser.add_argument('--warmup', type=int, default=2)
    parser.add_argument('--cudnn-workspace-ratio', type=float, help='Set the Jittor cuDNN workspace limit')
    parser.add_argument('--per-tensor-clip', action='store_true',
                        help='Compute the configured global gradient norm without concatenating gradients')
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if args.mode == 'two-epochs':
        for phase in ('epoch1', 'resume', 'readback'):
            subprocess.run([sys.executable, __file__, *sys.argv[1:], '--mode', phase], check=True)
        return
    if args.mode == 'readback':
        verify_final_inference(output)
        return
    if any((output / (args.mode + ext)).exists() for ext in ('.json', '.jsonl')):
        raise FileExistsError(f'Existing {args.mode} evidence in {output}; use a new output directory')

    from mmengine.config import Config
    from mmengine.registry import HOOKS
    import train
    HOOKS.register_module(module=TrainingEvidence)
    cfg = Config.fromfile(ROOT / 'configs' / CONFIGS[args.model])
    if args.cudnn_workspace_ratio is not None:
        cfg.env_cfg.cudnn_workspace_ratio = args.cudnn_workspace_ratio
    root = args.coco_root.resolve()
    ann = root / args.train_ann
    benchmark = args.mode == 'benchmark'
    official_lr = cfg.optim_wrapper.optimizer.lr
    reference_batch = cfg.auto_scale_lr.base_batch_size
    if not benchmark:
        cfg.optim_wrapper.optimizer.lr = official_lr / reference_batch
    if args.per_tensor_clip:
        if not cfg.optim_wrapper.get('clip_grad'):
            raise ValueError('The selected configuration does not specify gradient clipping')
        cfg.optim_wrapper.clip_grad.per_tensor = True
    if benchmark:
        source = json.loads(ann.read_text())
        if not 0 <= args.warmup < args.benchmark_images <= len(source['images']):
            raise ValueError('Require 0 <= warmup < benchmark images <= available images')
        # All five detectors see the same COCO images, in the same order and dimensions.
        source['images'] = sorted(source['images'], key=lambda image: image['id'])[:args.benchmark_images]
        ids = {image['id'] for image in source['images']}
        source['annotations'] = [a for a in source['annotations'] if a['image_id'] in ids]
        ann = output / 'benchmark_annotations.json'
        save_json(ann, source)
    cfg.train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=2 if args.mode == 'resume' else 1,
                         val_interval=3)
    cfg.randomness = dict(seed=0)
    cfg.model.backbone.init_cfg = None
    if args.vocab:
        cfg.model.vocab_path = str(args.vocab.resolve())
    cfg.load_from = None
    for loader, split_ann in ((cfg.train_dataloader, ann), (cfg.val_dataloader, root / args.val_ann)):
        loader.dataset.data_root = str(root)
        loader.dataset.ann_file = str(split_ann)
        loader.num_workers = 0
        loader.persistent_workers = False
        loader.batch_size = 1
        loader.drop_last = False
    cfg.train_dataloader.dataset.filter_cfg = dict(filter_empty_gt=False, min_size=0)
    cfg.train_dataloader.sampler.shuffle = not benchmark
    cfg.train_dataloader.pop('batch_sampler', None)
    pack = cfg.train_dataloader.dataset.pipeline[-1]
    cfg.train_dataloader.dataset.pipeline = [
        dict(type='LoadImageFromFile'), dict(type='LoadAnnotations', with_bbox=True),
        dict(type='Resize', scale=tuple(args.size), keep_ratio=False),
        dict(type='RandomFlip', prob=0.5), pack]
    cfg.val_evaluator.ann_file = str(root / args.val_ann)
    cfg.default_hooks.logger.interval = 10
    if benchmark:
        cfg.default_hooks.checkpoint.update(interval=99, save_last=False)
    else:
        cfg.default_hooks.checkpoint.update(interval=1, max_keep_ckpts=2)
    cfg.custom_hooks = list(cfg.get('custom_hooks', [])) + [
        dict(type='TrainingEvidence', priority='LOWEST', output=str(output), phase=args.mode,
             annotation=str(ann), warmup=args.warmup if benchmark else 0)]
    if args.mode == 'resume':
        checkpoints = list(output.glob('**/epoch_1.pth'))
        if len(checkpoints) != 1:
            raise RuntimeError(f'Expected one epoch_1.pth in {output}, found {checkpoints}')
        cfg.resume_from = str(checkpoints[0])
    else:
        cfg.load_from = str(args.checkpoint.resolve(strict=True))
    config = output / f'{args.mode}_config.py'
    cfg.dump(config)
    from models_jt.checkpoint import sha256
    settings = dict(model=args.model, image_size_wh=list(args.size), batch_size=1, seed=0,
                    initial_checkpoint=args.checkpoint.name, initial_checkpoint_sha256=sha256(args.checkpoint),
                    train_annotation_sha256=sha256(ann), official_lr=official_lr,
                    reference_batch_size=reference_batch, effective_base_lr=cfg.optim_wrapper.optimizer.lr,
                    lr_schedules=cfg.param_scheduler, cudnn_workspace_ratio=args.cudnn_workspace_ratio,
                    per_tensor_clip=args.per_tensor_clip,
                    memory_environment={k: os.environ[k] for k in ('use_temp_allocator', 'JT_SAVE_MEM',
                                        'device_mem_limit', 'cpu_mem_limit') if k in os.environ})
    save_json(output / f'{args.mode}_settings.json', settings)
    sys.argv = ['train.py', str(config), '--device', 'cuda', '--work-dir', str(output)]
    train.main()
    result_path = output / f'{args.mode}.json'
    result = json.loads(result_path.read_text())
    result.update(settings)
    if not benchmark:
        epoch = 1 if args.mode == 'epoch1' else 2
        paths = list(output.glob(f'{args.mode}_config/**/epoch_{epoch}.pth'))
        if len(paths) != 1:
            raise RuntimeError(f'Missing or ambiguous checkpoint for epoch {epoch}: {paths}')
        result['checkpoint'] = dict(path=str(paths[0].relative_to(output)), bytes=paths[0].stat().st_size,
                                    sha256=sha256(paths[0]))
    save_json(result_path, result)


if __name__ == '__main__':
    main()
