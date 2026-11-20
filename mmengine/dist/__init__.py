# Copyright (c) OpenMMLab. All rights reserved.
import functools
import numpy as np

import backends

if backends.NAME == 'pytorch':
    from .dist import (all_gather_object, all_reduce, all_gather, all_reduce_dict,
                       collect_results, gather, broadcast, gather_object,
                       sync_random_seed, broadcast_object_list,
                       collect_results_cpu, collect_results_gpu, all_reduce_params)
    from .utils import (get_dist_info, init_dist, init_local_group, get_backend,
                        get_world_size, get_rank, get_local_size, get_local_rank,
                        is_main_process, master_only, barrier, get_local_group,
                        is_distributed, get_default_group, get_data_device,
                        get_comm_device, cast_data_device, infer_launcher)
else:
    def get_dist_info():
        return backends.get_dist_info()

    def get_rank():
        return backends.get_rank()

    def get_world_size():
        return backends.get_world_size()

    def get_local_rank():
        return backends.get_rank()

    def get_local_size():
        return backends.get_world_size()

    def is_main_process():
        return backends.is_main_process()

    def is_distributed():
        return backends.get_world_size() > 1

    def master_only(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            if is_main_process():
                return func(*args, **kwargs)
        return wrapper

    def barrier():
        backends.barrier(is_distributed())

    def init_dist(launcher, backend='mpi', **kwargs):
        backends.init_distributed(dict(dist_cfg=dict(backend=backend, **kwargs)), launcher)

    def init_local_group(*args, **kwargs):
        return None

    def get_backend(*args, **kwargs):
        return 'mpi' if is_distributed() else None

    def get_local_group():
        return None

    def get_default_group():
        return None

    def get_data_device(data):
        return 'cpu'

    def get_comm_device(group=None):
        return 'cpu'

    def cast_data_device(data, device, out=None):
        return data

    def infer_launcher():
        return 'mpi' if is_distributed() else 'none'

    def sync_random_seed(seed=None, device=None):
        if seed is None:
            seed = int(np.random.randint(2**31))
        return int(seed)

    def broadcast_object_list(data, src=0, group=None):
        backends.broadcast_object_list(data, src=src)

    def collect_results(results, size, device='cpu', tmpdir=None):
        return backends.collect_results(results, size, device=device, tmpdir=tmpdir)

    def collect_results_cpu(result_part, size, tmpdir=None):
        return backends.collect_results(result_part, size, device='cpu', tmpdir=tmpdir)

    def collect_results_gpu(result_part, size):
        return backends.collect_results(result_part, size, device='gpu')

    def all_gather_object(data, group=None):
        return [data]

    def gather_object(data, dst=0, group=None):
        return [data] if is_main_process() else None

    def all_reduce(data, op='sum', group=None):
        return data

    def all_reduce_dict(py_dict, op='sum', group=None):
        return py_dict

    def all_reduce_params(params, coalesce=True, bucket_size_mb=-1, op='sum'):
        return None

    def all_gather(data, group=None):
        return [data]

    def gather(data, dst=0, group=None):
        return [data] if is_main_process() else None

    def broadcast(data, src=0, group=None):
        return data

__all__ = [
    'all_gather_object', 'all_reduce', 'all_gather', 'all_reduce_dict',
    'collect_results', 'collect_results_cpu', 'collect_results_gpu', 'gather',
    'broadcast', 'gather_object', 'sync_random_seed', 'broadcast_object_list',
    'get_dist_info', 'init_dist', 'init_local_group', 'get_backend',
    'get_world_size', 'get_rank', 'get_local_size', 'get_local_group',
    'get_local_rank', 'is_main_process', 'master_only', 'barrier',
    'is_distributed', 'get_default_group', 'all_reduce_params',
    'get_data_device', 'get_comm_device', 'cast_data_device', 'infer_launcher'
]
