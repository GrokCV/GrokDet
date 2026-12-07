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
        seed_list = [int(seed)]
        if is_distributed():
            backends.broadcast_object_list(seed_list, src=0)
        return int(seed_list[0])

    def broadcast_object_list(data, src=0, group=None):
        backends.broadcast_object_list(data, src=src)

    def collect_results(results, size, device='cpu', tmpdir=None):
        return backends.collect_results(results, size, device=device, tmpdir=tmpdir)

    def collect_results_cpu(result_part, size, tmpdir=None):
        return backends.collect_results(result_part, size, device='cpu', tmpdir=tmpdir)

    def collect_results_gpu(result_part, size):
        return backends.collect_results(result_part, size, device='gpu')

    def all_gather_object(data, group=None):
        if not is_distributed():
            return [data]
        rank, world_size = get_dist_info()
        gathered = []
        for src in range(world_size):
            slot = [data if rank == src else None]
            backends.broadcast_object_list(slot, src=src)
            gathered.append(slot[0])
        return gathered

    def gather_object(data, dst=0, group=None):
        gathered = all_gather_object(data, group=group)
        return gathered if get_rank() == dst else None

    def all_reduce(data, op='sum', group=None):
        if not is_distributed():
            return data
        op_key = str(op).lower()
        if backends.is_tensor(data):
            if op_key == 'sum':
                return data.mpi_all_reduce('add')
            if op_key == 'mean':
                return data.mpi_all_reduce('mean')
            raise NotImplementedError(
                f'Unsupported Jittor MPI all_reduce op: {op!r}')
        gathered = all_gather_object(data, group=group)
        if op_key == 'sum':
            return sum(gathered)
        if op_key == 'mean':
            return sum(gathered) / len(gathered)
        raise NotImplementedError(
            f'Unsupported Jittor MPI all_reduce op: {op!r}')

    def all_reduce_dict(py_dict, op='sum', group=None):
        if not is_distributed() or not py_dict:
            return py_dict
        op_key = str(op).lower()
        if op_key not in ('sum', 'mean'):
            raise NotImplementedError(
                f'Unsupported Jittor MPI all_reduce_dict op: {op!r}')
        reduced = type(py_dict)()
        for key in sorted(py_dict.keys()):
            val = py_dict[key]
            if backends.is_tensor(val):
                reduced[key] = all_reduce(val, op=op_key, group=group)
            else:
                gathered = all_gather_object(val, group=group)
                total = sum(gathered)
                reduced[key] = total / len(gathered) if op_key == 'mean' else total
        return reduced

    def all_reduce_params(params, coalesce=True, bucket_size_mb=-1, op='sum'):
        if not is_distributed():
            return None
        for p in params:
            if backends.is_tensor(p):
                p.assign(all_reduce(p, op=op))
        return None

    def all_gather(data, group=None):
        if not is_distributed():
            return [data]
        if backends.is_tensor(data):
            import jittor as jt
            arrays = all_gather_object(backends.to_numpy(data), group=group)
            return [jt.array(arr) for arr in arrays]
        return all_gather_object(data, group=group)

    def gather(data, dst=0, group=None):
        gathered = all_gather(data, group=group)
        return gathered if get_rank() == dst else None

    def broadcast(data, src=0, group=None):
        if not is_distributed():
            return data
        if backends.is_tensor(data):
            return data.mpi_broadcast(src)
        slot = [data if get_rank() == src else None]
        backends.broadcast_object_list(slot, src=src)
        return slot[0]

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
