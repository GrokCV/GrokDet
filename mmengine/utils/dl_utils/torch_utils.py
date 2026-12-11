# Copyright (c) OpenMMLab. All rights reserved.
import torch
from torch.nn import SyncBatchNorm
from torch.nn.modules.batchnorm import _BatchNorm
from torch.nn.modules.instancenorm import _InstanceNorm

TORCH_VERSION = torch.__version__

__all__ = [
    'TORCH_VERSION', 'SyncBatchNorm', '_BatchNorm', '_InstanceNorm',
    'is_rocm_pytorch', 'get_build_config'
]


def is_rocm_pytorch() -> bool:
    if torch.version.hip is None:
        return False
    try:
        from torch.utils.cpp_extension import ROCM_HOME
    except ImportError:
        return False
    return ROCM_HOME is not None


def get_build_config():
    return torch.__config__.show()
