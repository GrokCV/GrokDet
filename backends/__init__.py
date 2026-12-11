"""Single-point backend selector for GrokDet.

This module is the only place in the repository that chooses between the
PyTorch and Jittor backends. All callers import unified primitives from
``backends`` without scattering ``if/else`` framework branches.
"""

import importlib.util
import os


def _detect_backend() -> str:
    env_backend = os.environ.get('GROKDET_BACKEND', '').strip().lower()
    if env_backend:
        if env_backend not in ('pytorch', 'jittor'):
            raise ValueError(
                f'Unsupported GROKDET_BACKEND="{env_backend}". '
                'Expected "pytorch" or "jittor".')
        return env_backend

    has_torch = importlib.util.find_spec('torch') is not None
    has_jittor = importlib.util.find_spec('jittor') is not None

    if has_torch:
        return 'pytorch'
    if has_jittor:
        return 'jittor'

    raise ImportError(
        'Neither PyTorch ("torch") nor Jittor ("jittor") is installed in the '
        'current Python environment.')


BACKEND = _detect_backend()

if BACKEND == 'jittor':
    from . import jittor_backend as backend
else:
    from . import pytorch_backend as backend

NAME = backend.NAME
DatasetBase = backend.DatasetBase
SamplerBase = backend.SamplerBase
BatchSamplerBase = backend.BatchSamplerBase
Sequential = backend.Sequential

is_tensor = backend.is_tensor
is_module = backend.is_module
to_tensor = backend.to_tensor
to_pipeline_tensor = backend.to_pipeline_tensor
to_numpy = backend.to_numpy
to_cpu = backend.to_cpu
tensor_to_float = backend.tensor_to_float
detach_scalar = backend.detach_scalar
batch_tensors_to_floats = backend.batch_tensors_to_floats
resolve_basic_layer_class = backend.resolve_basic_layer_class
make_sampler_generator = backend.make_sampler_generator
randperm = backend.randperm

no_grad = backend.no_grad
inference_mode = backend.inference_mode
to_device = backend.to_device
resolve_device = backend.resolve_device
set_seed = backend.set_seed
set_worker_seed = backend.set_worker_seed
setup_runtime_environment = backend.setup_runtime_environment
set_cudnn_benchmark = backend.set_cudnn_benchmark
default_pin_memory = backend.default_pin_memory
configure_data_preprocessor = backend.configure_data_preprocessor
autocast_context = backend.autocast_context
optimize_model_for_inference = backend.optimize_model_for_inference

get_catalog_modules = backend.get_catalog_modules
default_collate = backend.default_collate
build_dataloader = backend.build_dataloader
build_optim_wrapper = backend.build_optim_wrapper

save_checkpoint = backend.save_checkpoint
load_checkpoint = backend.load_checkpoint

init_distributed = backend.init_distributed
get_dist_info = backend.get_dist_info
get_rank = backend.get_rank
get_world_size = backend.get_world_size
is_main_process = backend.is_main_process
barrier = backend.barrier
sync_string_from_rank0 = backend.sync_string_from_rank0
broadcast_object_list = backend.broadcast_object_list
collect_results = backend.collect_results
wrap_model_for_distributed_training = backend.wrap_model_for_distributed_training
destroy_process_group = backend.destroy_process_group

should_skip_init_weights = backend.should_skip_init_weights
resume_train_iterator = backend.resume_train_iterator
register_hook_helpers = backend.register_hook_helpers

__all__ = [
    'BACKEND', 'NAME', 'backend',
    'DatasetBase', 'SamplerBase', 'BatchSamplerBase', 'Sequential',
    'is_tensor', 'is_module', 'to_tensor', 'to_pipeline_tensor', 'to_numpy', 'to_cpu',
    'tensor_to_float', 'detach_scalar', 'batch_tensors_to_floats', 'resolve_basic_layer_class',
    'make_sampler_generator', 'randperm', 'no_grad', 'inference_mode', 'to_device', 'resolve_device',
    'set_seed', 'set_worker_seed', 'setup_runtime_environment', 'set_cudnn_benchmark',
    'default_pin_memory', 'configure_data_preprocessor', 'autocast_context',
    'optimize_model_for_inference', 'get_catalog_modules',
    'default_collate', 'build_dataloader', 'build_optim_wrapper',
    'save_checkpoint', 'load_checkpoint', 'init_distributed', 'get_dist_info',
    'get_rank', 'get_world_size', 'is_main_process', 'barrier',
    'sync_string_from_rank0', 'broadcast_object_list', 'collect_results',
    'wrap_model_for_distributed_training', 'destroy_process_group',
    'should_skip_init_weights', 'resume_train_iterator', 'register_hook_helpers',
]
