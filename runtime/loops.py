"""Train and validation loops for the lightweight runtime."""

from typing import Any, Dict, Iterator, List, Optional, Tuple

import backends
from mmengine.hooks.checkpoint_hook import CheckpointHook
from mmengine.hooks.logger_hook import LoggerHook

from .builders import (build_val_evaluator, process_eval_batch,
                       reset_evaluator_results, resolve_evaluation_size,
                       set_epoch_for_dataloader, set_evaluator_dataset_meta)
from .common import (get_configured_metric, require_dataset_meta)


class _DeferredScalarBuffer:
    """Batch GPU scalar tensors across iterations to avoid per-iter CUDA syncs."""

    def __init__(self, max_pending: int = 50) -> None:
        self.max_pending = max(1, int(max_pending))
        self._records: List[Tuple[List[str], List[Any], float]] = []

    def __len__(self) -> int:
        return len(self._records)

    def record(self, log_vars: Dict[str, Any], lr: float) -> None:
        names = list(log_vars.keys())
        values = [backends.detach_scalar(log_vars[name]) for name in names]
        self._records.append((names, values, float(lr)))

    def flush(self, message_hub) -> float:
        if not self._records:
            return 0.0
        flat_values: List[Any] = []
        for _, values, _ in self._records:
            flat_values.extend(values)
        floats = backends.batch_tensors_to_floats(flat_values)

        loss_sum = 0.0
        cursor = 0
        for names, values, lr in self._records:
            count = len(values)
            record_floats = floats[cursor:cursor + count]
            cursor += count
            for name, fval in zip(names, record_floats):
                message_hub.update_scalar(f'train/{name}', fval)
                if name == 'loss':
                    loss_sum += fval
            message_hub.update_scalar('train/lr', lr)

        self._records.clear()
        return loss_sum


def _resolve_flush_intervals(runner) -> Tuple[int, Optional[int]]:
    logger_interval = 1
    ckpt_iter_interval = None
    hook_manager = getattr(runner, 'hook_manager', None)
    if hook_manager is not None:
        if hook_manager.has_hook_type(LoggerHook):
            logger_interval = max(
                1, int(getattr(hook_manager.get_hook(LoggerHook), 'interval', 1)))
        if hook_manager.has_hook_type(CheckpointHook):
            ckpt_hook = hook_manager.get_hook(CheckpointHook)
            if not bool(getattr(ckpt_hook, 'by_epoch', True)):
                ckpt_iter_interval = max(
                    1, int(getattr(ckpt_hook, 'interval', 1)))
    return logger_interval, ckpt_iter_interval


def run_train_step(runner,
                   data_batch,
                   epoch,
                   global_iter,
                   scalar_buffer: Optional[_DeferredScalarBuffer] = None):
    runner.message_hub.update_info('epoch', epoch)
    runner.message_hub.update_info('iter', global_iter)

    log_vars = runner.model.train_step(data_batch, runner.optim_wrapper)
    lr = float(runner.optim_wrapper.get_lr()['lr'][0])

    if scalar_buffer is not None:
        scalar_buffer.record(log_vars, lr)
        return log_vars, 0.0

    names = list(log_vars.keys())
    floats = backends.batch_tensors_to_floats([log_vars[name] for name in names])
    loss_value = 0.0
    for name, fval in zip(names, floats):
        runner.message_hub.update_scalar(f'train/{name}', fval)
        if name == 'loss':
            loss_value = fval
    runner.message_hub.update_scalar('train/lr', lr)
    return log_vars, loss_value


class EpochBasedTrainLoop:

    def __init__(self, runner, val_loop) -> None:
        self.runner = runner
        self.val_loop = val_loop
        self.dataloader = runner.train_dataloader

    def run(self) -> None:
        runner = self.runner
        global_iter = runner.global_iter

        for epoch in range(runner.start_epoch, runner.max_epochs):
            epoch_for_log = epoch + 1
            runner.message_hub.update_info('epoch', epoch)
            runner.logger.info(
                f'Epoch {epoch_for_log}/{runner.max_epochs} started')
            runner.epoch = epoch
            runner.iter = global_iter
            runner.hook_manager.call('before_train_epoch', runner)

            avg_loss, global_iter = self.run_epoch(epoch, global_iter)

            runner.epoch = epoch
            runner.iter = global_iter
            runner.global_iter = global_iter
            runner.hook_manager.call('after_train_epoch', runner)

            runner.logger.info(
                f'Epoch {epoch_for_log} training done, average loss: {avg_loss:.4f}'
            )

            if (epoch_for_log % runner.val_interval) == 0:
                runner.logger.info(
                    f'Start validation at epoch {epoch_for_log}...')
                runner.epoch = epoch_for_log
                runner.iter = global_iter
                val_metrics = self.val_loop.run()
                if runner.val_metric_key:
                    metric_value = get_configured_metric(
                        val_metrics, runner.val_metric_key)
                    runner.logger.info(
                        f'Validation {runner.val_metric_key}: '
                        f'{metric_value:.6f}')

            runner.logger.info(f'Epoch {epoch_for_log} completed')
            runner.logger.info('-' * 60)

        runner.global_iter = global_iter

    def run_epoch(self, epoch, global_iter):
        runner = self.runner
        runner.model.train()
        set_epoch_for_dataloader(self.dataloader, epoch)
        total_loss = 0.0
        valid_batches = 0
        num_batches = len(self.dataloader)
        logger_interval, ckpt_iter_interval = _resolve_flush_intervals(runner)
        scalar_buffer = _DeferredScalarBuffer(max_pending=logger_interval)

        runner.optim_wrapper.initialize_count_status(
            runner.model,
            init_counts=global_iter,
            max_counts=global_iter + num_batches)

        for batch_idx, data_batch in enumerate(self.dataloader):
            runner.epoch = epoch
            runner.iter = global_iter
            runner.hook_manager.call(
                'before_train_iter',
                runner,
                batch_idx=batch_idx,
                data_batch=data_batch)

            log_vars, _ = run_train_step(
                runner=runner,
                data_batch=data_batch,
                epoch=epoch,
                global_iter=global_iter,
                scalar_buffer=scalar_buffer)

            should_flush = (
                ((batch_idx + 1) % logger_interval == 0)
                or (batch_idx + 1 == num_batches)
                or (ckpt_iter_interval is not None
                    and (global_iter + 1) % ckpt_iter_interval == 0)
                or (len(scalar_buffer) >= scalar_buffer.max_pending)
            )
            if should_flush:
                total_loss += scalar_buffer.flush(runner.message_hub)

            runner.hook_manager.call(
                'after_train_iter',
                runner,
                batch_idx=batch_idx,
                data_batch=data_batch,
                outputs=log_vars)

            valid_batches += 1
            global_iter += 1

        total_loss += scalar_buffer.flush(runner.message_hub)

        if valid_batches == 0:
            raise RuntimeError('Training epoch produced zero batches.')
        return total_loss / valid_batches, global_iter


class IterBasedTrainLoop:

    def __init__(self, runner, val_loop) -> None:
        self.runner = runner
        self.val_loop = val_loop
        self.dataloader = runner.train_dataloader

    def run(self) -> None:
        runner = self.runner
        runner.model.train()
        iters_per_epoch = len(self.dataloader)
        current_epoch = runner.global_iter // iters_per_epoch
        runner.message_hub.update_info('epoch', current_epoch)
        runner.message_hub.update_info('iter', runner.global_iter)

        train_iterator = self.create_train_iterator(current_epoch)
        backends.resume_train_iterator(
            train_iterator, runner.global_iter % iters_per_epoch)
        runner.optim_wrapper.initialize_count_status(
            runner.model, init_counts=runner.global_iter, max_counts=runner.max_iters)

        epoch_loss = 0.0
        epoch_batches = 0
        global_iter = runner.global_iter
        logger_interval, ckpt_iter_interval = _resolve_flush_intervals(runner)
        scalar_buffer = _DeferredScalarBuffer(max_pending=logger_interval)

        runner.logger.info(
            f'Starting IterBasedTrainLoop: max_iters={runner.max_iters}, '
            f'iters_per_epoch={iters_per_epoch}, start_iter={global_iter}')

        while global_iter < runner.max_iters:
            pseudo_epoch = global_iter // iters_per_epoch
            if pseudo_epoch != current_epoch:
                epoch_loss += scalar_buffer.flush(runner.message_hub)
                runner.logger.info(
                    f'Pseudo epoch {current_epoch + 1} completed, average loss: '
                    f'{epoch_loss / epoch_batches:.4f}')
                current_epoch = pseudo_epoch
                epoch_loss = 0.0
                epoch_batches = 0
                runner.message_hub.update_info('epoch', current_epoch)

            try:
                data_batch = next(train_iterator)
            except StopIteration:
                train_iterator = self.create_train_iterator(current_epoch)
                data_batch = next(train_iterator)

            runner.epoch = current_epoch
            runner.iter = global_iter
            inner_batch_idx = global_iter % iters_per_epoch

            runner.hook_manager.call(
                'before_train_iter',
                runner,
                batch_idx=inner_batch_idx,
                data_batch=data_batch)

            log_vars, _ = run_train_step(
                runner=runner,
                data_batch=data_batch,
                epoch=current_epoch,
                global_iter=global_iter,
                scalar_buffer=scalar_buffer)

            next_iter = global_iter + 1
            will_validate = (
                (next_iter % runner.val_interval == 0)
                or (next_iter == runner.max_iters)
            )
            should_flush = (
                ((inner_batch_idx + 1) % logger_interval == 0)
                or (inner_batch_idx + 1 == iters_per_epoch)
                or will_validate
                or (ckpt_iter_interval is not None
                    and next_iter % ckpt_iter_interval == 0)
                or (len(scalar_buffer) >= scalar_buffer.max_pending)
            )
            if should_flush:
                epoch_loss += scalar_buffer.flush(runner.message_hub)

            runner.hook_manager.call(
                'after_train_iter',
                runner,
                batch_idx=inner_batch_idx,
                data_batch=data_batch,
                outputs=log_vars)

            global_iter = next_iter
            runner.global_iter = global_iter
            epoch_batches += 1

            if will_validate:
                runner.logger.info(f'Start validation at iter {global_iter}...')
                runner.iter = global_iter
                runner.epoch = current_epoch
                last_val_metrics = self.val_loop.run()
                if runner.val_metric_key:
                    metric_value = get_configured_metric(
                        last_val_metrics, runner.val_metric_key)
                    runner.logger.info(
                        f'Validation {runner.val_metric_key}: '
                        f'{metric_value:.6f}')
                runner.logger.info('-' * 60)

        epoch_loss += scalar_buffer.flush(runner.message_hub)

        if epoch_batches == 0:
            raise RuntimeError(
                'IterBasedTrainLoop produced zero batches. Check '
                'resume iter/max_iters and dataloader length.')

        runner.logger.info(
            f'Pseudo epoch {current_epoch + 1} completed, average loss: '
            f'{epoch_loss / epoch_batches:.4f}')
        runner.global_iter = global_iter

    def create_train_iterator(self, epoch: int) -> Iterator:
        set_epoch_for_dataloader(self.dataloader, epoch)
        return iter(self.dataloader)


class ValLoop:

    def __init__(self, runner) -> None:
        self.runner = runner
        self.dataloader = runner.val_dataloader
        self.dataset = runner.val_dataset
        self.evaluator = None

    def run(self):
        """Evaluate model via BaseModel.val_step + evaluator.process/evaluate."""
        runner = self.runner
        if self.evaluator is None:
            self.evaluator = build_val_evaluator(runner.cfg)
        evaluator = self.evaluator
        dataset_meta = require_dataset_meta(self.dataset, self.dataloader,
                                            'val_dataloader.dataset')
        set_evaluator_dataset_meta(evaluator, dataset_meta)

        reset_evaluator_results(evaluator)

        runner.model.eval()
        try:
            runner.hook_manager.call('before_val', runner)
            runner.hook_manager.call('before_val_epoch', runner)

            with backends.inference_mode():
                for batch_idx, data_batch in enumerate(self.dataloader):
                    runner.hook_manager.call(
                        'before_val_iter',
                        runner,
                        batch_idx=batch_idx,
                        data_batch=data_batch)
                    outputs = runner.model.val_step(data_batch)
                    process_eval_batch(evaluator, data_batch, outputs)
                    runner.hook_manager.call(
                        'after_val_iter',
                        runner,
                        batch_idx=batch_idx,
                        data_batch=data_batch,
                        outputs=outputs)

            evaluation_size = resolve_evaluation_size(
                self.dataloader, self.dataloader.dataset)
            metrics = evaluator.evaluate(size=evaluation_size)

            metric_items = []
            for name, value in metrics.items():
                if isinstance(value, (int, float)):
                    runner.message_hub.update_scalar(f'val/{name}', float(value))
                    metric_items.append(f'{name}: {float(value):.6f}')
                else:
                    metric_items.append(f'{name}: {value}')
            runner.logger.info('Validation metrics -> ' + ', '.join(metric_items))

            runner.hook_manager.call('after_val_epoch', runner, metrics=metrics)

            return metrics
        finally:
            runner.hook_manager.call('after_val', runner)
            runner.model.train()
