# Copyright (c) OpenMMLab. All rights reserved.
try:
    from mmengine.model.wrappers import is_model_wrapper
except ImportError:
    def is_model_wrapper(model):
        return False

from mmengine.hooks.hook import Hook


class SetEpochInfoHook(Hook):
    """Set runner's epoch information to the model."""

    def before_train_epoch(self, runner):
        epoch = runner.epoch
        model = runner.model
        if is_model_wrapper(model):
            model = model.module
        model.set_epoch(epoch)
