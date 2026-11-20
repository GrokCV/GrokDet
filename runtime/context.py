"""Runtime context exposed to MMEngine-style hooks."""

import os
from datetime import datetime
from types import SimpleNamespace

import backends


class RuntimeContext:
    """State container passed to hooks as the ``runner`` argument."""

    def __init__(self,
                 model,
                 cfg,
                 work_dir,
                 logger,
                 message_hub,
                 optim_wrapper,
                 param_schedulers,
                 log_processor,
                 visualizer,
                 train_dataloader,
                 val_dataloader,
                 val_dataset,
                 hook_manager,
                 loop_type,
                 val_interval,
                 val_metric_key,
                 max_epochs,
                 max_iters,
                 timestamp=None):
        self.model = model
        self.cfg = cfg
        self.work_dir = work_dir
        self.logger = logger
        self.message_hub = message_hub
        self.optim_wrapper = optim_wrapper
        self.param_schedulers = param_schedulers
        self.log_processor = log_processor
        self.visualizer = visualizer
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        self.val_dataset = val_dataset
        self.test_dataloader = None
        self.hook_manager = hook_manager
        self.loop_type = loop_type
        self.val_interval = val_interval
        self.val_metric_key = val_metric_key
        self.max_epochs = max_epochs
        self.max_iters = max_iters
        self.start_epoch = 0
        self.global_iter = 0
        self.epoch = 0
        self.iter = 0
        self.seed = cfg.get('randomness', {}).get('seed', None)
        self.timestamp = timestamp or datetime.now().strftime('%Y%m%d_%H%M%S')
        self.experiment_name = os.path.basename(os.path.normpath(work_dir))
        self.log_dir = work_dir
        self._log_dir = work_dir
        self.train_loop = SimpleNamespace(dataloader=train_dataloader)
        self._train_loop = self.train_loop
        self.val_loop = None
        self._resume = False

    def save_checkpoint(self,
                        out_dir,
                        filename,
                        file_client_args=None,
                        save_optimizer=True,
                        save_param_scheduler=True,
                        meta=None,
                        by_epoch=True,
                        backend_args=None,
                        **kwargs) -> None:
        if not backends.is_main_process():
            return

        os.makedirs(out_dir, exist_ok=True)
        file_path = filename if os.path.isabs(filename) else os.path.join(
            out_dir, filename)
        checkpoint_meta = meta.copy() if meta is not None else {}

        def _before_save(checkpoint):
            self.hook_manager.call(
                'before_save_checkpoint', self, checkpoint=checkpoint)

        backends.save_checkpoint(
            model=self.model,
            optim_wrapper=self.optim_wrapper,
            param_schedulers=self.param_schedulers,
            message_hub=self.message_hub,
            epoch=checkpoint_meta.get('epoch', self.epoch),
            iter_num=checkpoint_meta.get('iter', self.iter),
            meta=checkpoint_meta,
            file_path=file_path,
            save_optimizer=save_optimizer,
            save_param_scheduler=save_param_scheduler,
            file_client_args=file_client_args,
            backend_args=backend_args,
            before_save_callback=_before_save)
