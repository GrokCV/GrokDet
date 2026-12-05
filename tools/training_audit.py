"""Audit training and checkpoint restoration; the validation metric counts images only."""
import hashlib
import json
from pathlib import Path
import time

import numpy as np

import backends
from mmengine.hooks import Hook
from mmengine.logging.history_buffer import HistoryBuffer
from mmengine.registry import HOOKS


def synchronize():
    if backends.NAME == 'jittor':
        import jittor as jt
        jt.sync_all(True)
    else:
        import torch
        torch.cuda.synchronize()


def array(value):
    if isinstance(value, np.ndarray):
        return value
    if backends.NAME == 'pytorch' and hasattr(value, 'detach'):
        return value.detach().cpu().numpy()
    return value.numpy()


def fingerprint(value):
    """Compare nested states without relying on tensor truth values."""
    digest = hashlib.sha256()

    def visit(item):
        if isinstance(item, np.ndarray) or hasattr(item, 'numpy'):
            data = array(item)
            digest.update(str((str(data.dtype), data.shape)).encode())
            digest.update(np.ascontiguousarray(data).tobytes())
        elif isinstance(item, dict):
            for key in sorted(item, key=repr):
                visit(key)
                visit(item[key])
        elif isinstance(item, (tuple, list)):
            digest.update(b'sequence')
            for child in item:
                visit(child)
        elif isinstance(item, HistoryBuffer):
            # __getstate__ temporarily injects callable metadata into __dict__.
            # Compare the histories that affect logging and their retention.
            visit(dict(data=item.data, max_length=item.max_length))
        elif hasattr(item, '__dict__'):
            visit(vars(item))
        else:
            digest.update(repr(item).encode())
            digest.update(b'\0')

    visit(value)
    return digest.hexdigest()


@HOOKS.register_module()
class TrainingAuditHook(Hook):
    priority = 'VERY_HIGH'

    def __init__(self):
        self.before = {}
        self.rows = []
        self.gradients = []
        self.audit = False
        self.captured_gradients = []

    def after_load_checkpoint(self, runner, checkpoint):
        if not runner._resume:
            return
        from runtime.checkpoint import scheduler_state_dict
        checks = dict(
            model=fingerprint(runner.model.state_dict()) == fingerprint(checkpoint['state_dict']),
            optimizer=fingerprint(runner.optim_wrapper.state_dict()) == fingerprint(checkpoint['optim_wrapper']),
            scheduler=fingerprint(scheduler_state_dict(runner.param_schedulers)) == fingerprint(checkpoint['scheduler']),
            message_hub=fingerprint(runner.message_hub.state_dict()) == fingerprint(checkpoint['message_hub']),
            iteration=runner.global_iter == checkpoint['iter'],
            epoch=runner.start_epoch == checkpoint['epoch'])
        hub_actual = runner.message_hub.state_dict()
        hub_expected = checkpoint['message_hub']
        hub_differences = {}
        for section in hub_expected:
            actual = hub_actual[section]
            expected = hub_expected[section]
            hub_differences[section] = {
                key: dict(expected=repr(expected.get(key))[:500], actual=repr(actual.get(key))[:500])
                for key in set(expected) | set(actual)
                if fingerprint(expected.get(key)) != fingerprint(actual.get(key))}
        Path(runner.work_dir, 'resume-audit.json').write_text(
            json.dumps(dict(iter=runner.global_iter, checks=checks,
                            message_hub_differences=hub_differences), indent=2))
        if not all(checks.values()):
            raise RuntimeError(f'Checkpoint state did not restore exactly: {checks}')

    def before_train(self, runner):
        self.path = Path(runner.work_dir)
        self.log = (self.path / 'training-audit.jsonl').open('w')
        self.previous_end = time.perf_counter()
        optimizer = runner.optim_wrapper.optimizer
        if backends.NAME == 'pytorch':
            # OptimWrapper clears gradients immediately after step().
            self.step_handle = optimizer.register_step_pre_hook(
                lambda opt, args, kwargs: self.capture_gradients(runner))
        else:
            self.original_backward = optimizer.backward

            def audited_backward(*args, **kwargs):
                result = self.original_backward(*args, **kwargs)
                self.capture_gradients(runner)
                return result

            optimizer.backward = audited_backward

    def capture_gradients(self, runner):
        if not self.audit:
            return
        names = dict(runner.model.named_parameters())
        if backends.NAME == 'jittor':
            optimizer = runner.optim_wrapper.optimizer
            gradients = {id(param): grad for group in optimizer.param_groups
                         for param, grad in zip(group['params'], group.get('grads', []))}
        else:
            gradients = {id(param): param.grad for param in names.values() if param.grad is not None}
        self.captured_gradients = []
        for key, parameter in names.items():
            if not parameter.requires_grad:
                continue
            grad = gradients.get(id(parameter))
            value = dict(name=key, gradient_present=grad is not None)
            if grad is not None:
                data = array(grad)
                value.update(finite=bool(np.isfinite(data).all()),
                             norm=float(np.linalg.norm(data.astype(np.float64))),
                             nonzero=int(np.count_nonzero(data)))
            self.captured_gradients.append(value)

    def before_train_iter(self, runner, batch_idx, data_batch=None):
        synchronize()
        self.data_wait = time.perf_counter() - self.previous_end
        self.audit = runner.iter in (0, 1, 19, 99, 199, 200, 204)
        self.captured_gradients = []
        self.image_ids = [int(sample.img_id) for sample in data_batch['data_samples']]
        if self.audit:
            names = dict(runner.model.named_parameters())
            keys = ('backbone.net.layer2.0.conv1.weight', 'backbone.layer2.0.conv1.weight',
                    'neck.lateral_convs.0.conv.weight', 'neck.lateral_convs.0.weight',
                    'bbox_head.conv_cls.weight',
                    'bbox_head.conv_reg.weight', 'bbox_head.conv_coeff.weight',
                    'mask_head.protonet.0.weight', 'mask_head.segm_branch.segm_conv.weight',
                    'rpn_head.rpn_cls.weight', 'rpn_head.rpn_reg.weight',
                    'roi_head.bbox_head.fc_cls.weight', 'roi_head.bbox_head.fc_reg.weight',
                    'roi_head.mask_head.conv_logits.weight', 'semantic_head.conv_logits.weight')
            self.before = {key: array(names[key]).copy() for key in keys if key in names}
        self.start = time.perf_counter()

    def after_train_iter(self, runner, batch_idx, data_batch=None, outputs=None):
        synchronize()
        seconds = time.perf_counter() - self.start
        losses = {key: float(value) for key, value in outputs.items()}
        if not all(np.isfinite(value) for value in losses.values()):
            raise RuntimeError(f'Non-finite training output at step {runner.iter}')
        row = dict(iter=runner.iter, image_ids=self.image_ids, seconds=seconds,
                   data_wait_seconds=self.data_wait, lr=runner.optim_wrapper.get_lr()['lr'], losses=losses)
        self.rows.append(row)
        self.log.write(json.dumps(row) + '\n')
        self.log.flush()
        if self.audit:
            names = dict(runner.model.named_parameters())
            updates = {key: float(np.max(np.abs(array(names[key]) - before)))
                       for key, before in self.before.items()}
            self.gradients.append(dict(iter=runner.iter, parameters=self.captured_gradients,
                                       maximum_parameter_changes=updates))
            (self.path / 'gradient-audit.json').write_text(json.dumps(self.gradients, indent=2))
            if not self.captured_gradients or any(not value.get('finite', True)
                                                  for value in self.captured_gradients):
                raise RuntimeError('Missing gradient capture or non-finite gradient')
            runner.logger.info('Gradient audit at iter %s: %s', runner.iter, updates)
        self.previous_end = time.perf_counter()

    def after_train(self, runner):
        self.log.close()
        if backends.NAME == 'pytorch':
            self.step_handle.remove()
        else:
            runner.optim_wrapper.optimizer.backward = self.original_backward
        stable = [row for row in self.rows if row['iter'] >= 50 and row['iter'] not in (99, 199, 200, 204)]
        timing = np.array([row['seconds'] for row in stable])
        summary = dict(backend=backends.NAME, steps=len(self.rows), first_iter=self.rows[0]['iter'],
                       last_iter=self.rows[-1]['iter'], first_loss=self.rows[0]['losses'],
                       last_loss=self.rows[-1]['losses'], timing_samples=len(stable))
        if len(timing):
            summary.update(median_step_seconds=float(np.median(timing)),
                           p95_step_seconds=float(np.percentile(timing, 95)),
                           mean_step_seconds=float(np.mean(timing)))
        parameter_names = dict(runner.model.named_parameters())
        branches = {}
        for prefix in sorted({name.split('.')[0] for name in self.before}):
            gradients = [p for row in self.gradients for p in row['parameters']
                         if p['name'].startswith(prefix + '.')]
            updates = [v for row in self.gradients for name, v in row['maximum_parameter_changes'].items()
                       if name.startswith(prefix + '.') and parameter_names[name].requires_grad]
            branches[prefix] = dict(nonzero_gradient=any(p.get('nonzero', 0) > 0 for p in gradients),
                                    parameter_updated=any(value > 0 for value in updates))
        summary['branches'] = branches
        selected = {}
        for name in self.before:
            if not parameter_names[name].requires_grad:
                continue
            gradients = [p for row in self.gradients for p in row['parameters'] if p['name'] == name]
            selected[name] = dict(nonzero_gradient=any(p.get('nonzero', 0) > 0 for p in gradients),
                                  parameter_updated=any(row['maximum_parameter_changes'].get(name, 0) > 0
                                                        for row in self.gradients))
        summary['selected_parameter_checks'] = selected
        (self.path / 'training-summary.json').write_text(json.dumps(summary, indent=2))
        if not branches or not all(all(value.values()) for value in branches.values()):
            raise RuntimeError(f'A training branch did not receive gradients and updates: {branches}')
