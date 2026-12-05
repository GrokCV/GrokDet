"""Train and validation loops for the lightweight runtime."""

from typing import Iterator

import backends

from .builders import (build_val_evaluator, process_eval_batch,
                       reset_evaluator_results, set_epoch_for_dataloader)
from .common import (get_configured_metric, require_dataset_meta,
                     tensor_to_float)


def run_train_step(runner, data_batch, epoch, global_iter):
    runner.message_hub.update_info('epoch', epoch)
    runner.message_hub.update_info('iter', global_iter)

    log_vars = runner.model.train_step(data_batch, runner.optim_wrapper)
    for name, value in log_vars.items():
        runner.message_hub.update_scalar(f'train/{name}', tensor_to_float(value))
    runner.message_hub.update_scalar('train/lr',
                                     runner.optim_wrapper.get_lr()['lr'][0])

    return log_vars, tensor_to_float(log_vars['loss'])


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

            log_vars, loss_value = run_train_step(
                runner=runner,
                data_batch=data_batch,
                epoch=epoch,
                global_iter=global_iter)

            runner.hook_manager.call(
                'after_train_iter',
                runner,
                batch_idx=batch_idx,
                data_batch=data_batch,
                outputs=log_vars)

            total_loss += loss_value
            valid_batches += 1
            global_iter += 1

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
        # A resumed iteration can lie inside a pseudo epoch. Continue with
        # its next batch rather than replaying the beginning of that epoch.
        for _ in range(runner.global_iter % iters_per_epoch):
            next(train_iterator)
        runner.optim_wrapper.initialize_count_status(
            runner.model, init_counts=runner.global_iter, max_counts=runner.max_iters)

        epoch_loss = 0.0
        epoch_batches = 0
        global_iter = runner.global_iter

        runner.logger.info(
            f'Starting IterBasedTrainLoop: max_iters={runner.max_iters}, '
            f'iters_per_epoch={iters_per_epoch}, start_iter={global_iter}')

        while global_iter < runner.max_iters:
            pseudo_epoch = global_iter // iters_per_epoch
            if pseudo_epoch != current_epoch:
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

            log_vars, loss_value = run_train_step(
                runner=runner,
                data_batch=data_batch,
                epoch=current_epoch,
                global_iter=global_iter)

            runner.hook_manager.call(
                'after_train_iter',
                runner,
                batch_idx=inner_batch_idx,
                data_batch=data_batch,
                outputs=log_vars)

            global_iter += 1
            runner.global_iter = global_iter
            epoch_loss += loss_value
            epoch_batches += 1

            if ((global_iter % runner.val_interval == 0) or
                    (global_iter == runner.max_iters)):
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
        if isinstance(dataset_meta, list) and dataset_meta:
            if evaluator.__class__.__name__ != 'MultiDatasetsEvaluator':
                raise ValueError(
                    'dataset_meta is a list, but evaluator is not '
                    'MultiDatasetsEvaluator. Please align dataset/evaluator '
                    'types explicitly.')
        if hasattr(evaluator, 'dataset_meta') and dataset_meta is not None:
            evaluator.dataset_meta = dataset_meta

        reset_evaluator_results(evaluator)

        runner.model.eval()
        try:
            runner.hook_manager.call('before_val', runner)
            runner.hook_manager.call('before_val_epoch', runner)

            with backends.no_grad():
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

            metrics = evaluator.evaluate(size=len(self.dataloader.dataset))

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
