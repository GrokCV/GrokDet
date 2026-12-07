# Copyright (c) OpenMMLab. All rights reserved.
import functools
import pickle
import warnings
from collections import OrderedDict
from typing import Any, Optional, Tuple

import numpy as np
import backends
if backends.NAME == 'pytorch':
    import torch
    import torch.distributed as dist
    from torch._utils import (_flatten_dense_tensors, _take_tensors,
                              _unflatten_dense_tensors)
else:
    torch = None
    class _DistStub:
        ProcessGroup = Any
        class ReduceOp:
            SUM = 0
        @staticmethod
        def is_available():
            return False
        @staticmethod
        def is_initialized():
            return False
    dist = _DistStub()
    _flatten_dense_tensors = None
    _take_tensors = None
    _unflatten_dense_tensors = None


def get_dist_info(group: Optional[Any] = None) -> Tuple[int, int]:
    """获取分布式训练环境的基本信息。
    
    注意：
        在非分布式环境中调用会返回 (0, 1)。
    
    Args:
        group (ProcessGroup, optional): 要操作的进程组。如果为None，
            则使用默认进程组。默认为None。
    
    Returns:
        tuple[int, int]: 返回包含rank和world_size的元组。
    """
    if backends.NAME != 'pytorch' or torch is None:
        return backends.get_dist_info()
    if not (dist.is_available() and dist.is_initialized()):
        return 0, 1
    
    world_size = dist.get_world_size(group)
    rank = dist.get_rank(group)
    return rank, world_size


def _allreduce_coalesced(tensors, world_size, bucket_size_mb=-1):
    """分桶聚合张量。
    
    Args:
        tensors: 要聚合的张量列表
        world_size: 进程总数
        bucket_size_mb: 桶大小（MB），-1表示按类型分组
    """
    if bucket_size_mb > 0:
        bucket_size_bytes = bucket_size_mb * 1024 * 1024
        buckets = _take_tensors(tensors, bucket_size_bytes)
    else:
        buckets = OrderedDict()
        for tensor in tensors:
            tp = tensor.type()
            if tp not in buckets:
                buckets[tp] = []
            buckets[tp].append(tensor)
        buckets = buckets.values()

    for bucket in buckets:
        flat_tensors = _flatten_dense_tensors(bucket)
        dist.all_reduce(flat_tensors)
        flat_tensors.div_(world_size)
        for tensor, synced in zip(
                bucket, _unflatten_dense_tensors(flat_tensors, bucket)):
            tensor.copy_(synced)


def allreduce_grads(params, coalesce=True, bucket_size_mb=-1):
    """聚合梯度。
    
    Args:
        params (list[torch.Parameters]): 模型参数列表
        coalesce (bool, optional): 是否将参数作为一个整体进行allreduce。
            默认为True。
        bucket_size_mb (int, optional): 桶大小，单位为MB。
            默认为-1。
    """
    grads = [
        param.grad.data for param in params
        if param.requires_grad and param.grad is not None
    ]
    world_size = dist.get_world_size()
    if coalesce:
        _allreduce_coalesced(grads, world_size, bucket_size_mb)
    else:
        for tensor in grads:
            dist.all_reduce(tensor.div_(world_size))


def reduce_mean(tensor):
    """获取不同GPU上张量的均值。
    
    Args:
        tensor: 输入张量
    
    Returns:
        torch.Tensor: 均值张量
    """
    if not (dist.is_available() and dist.is_initialized()):
        return tensor
    tensor = tensor.clone()
    dist.all_reduce(tensor.div_(dist.get_world_size()), op=dist.ReduceOp.SUM)
    return tensor


def obj2tensor(pyobj, device='cuda'):
    """将可序列化的Python对象序列化为张量。
    
    Args:
        pyobj: Python对象
        device: 目标设备
    
    Returns:
        torch.Tensor: 序列化后的张量
    """
    storage = torch.ByteStorage.from_buffer(pickle.dumps(pyobj))
    return torch.ByteTensor(storage).to(device=device)


def tensor2obj(tensor):
    """将张量反序列化为可序列化的Python对象。
    
    Args:
        tensor: 输入张量
    
    Returns:
        object: 反序列化后的Python对象
    """
    return pickle.loads(tensor.cpu().numpy().tobytes())


@functools.lru_cache()
def _get_global_gloo_group():
    """返回基于gloo后端的进程组，包含所有rank。
    结果会被缓存。
    
    Returns:
        ProcessGroup: gloo进程组
    """
    if dist.get_backend() == 'nccl':
        return dist.new_group(backend='gloo')
    else:
        return dist.group.WORLD


def all_reduce_dict(py_dict, op='sum', group=None, to_float=True):
    """对Python字典对象应用all reduce操作。
    
    代码修改自 https://github.com/Megvii-BaseDetection/YOLOX/blob/main/yolox/utils/allreduce_norm.py
    
    注意：确保不同rank的py_dict具有相同的键，且值具有相同的形状。
    目前仅支持nccl后端。
    
    Args:
        py_dict (dict): 要应用all reduce操作的字典
        op (str): 操作符，可以是'sum'或'mean'。默认为'sum'
        group (ProcessGroup, optional): 分布式组。默认为None
        to_float (bool): 是否将字典的所有值转换为float。
            默认为True
    
    Returns:
        OrderedDict: 聚合后的Python字典对象
    """
    warnings.warn('group` is deprecated. Currently only supports NCCL backend.')
    _, world_size = get_dist_info()
    if world_size == 1:
        return py_dict

    # 跨不同设备的all reduce逻辑
    py_key = list(py_dict.keys())
    if not isinstance(py_dict, OrderedDict):
        py_key_tensor = obj2tensor(py_key)
        dist.broadcast(py_key_tensor, src=0)
        py_key = tensor2obj(py_key_tensor)

    tensor_shapes = [py_dict[k].shape for k in py_key]
    tensor_numels = [py_dict[k].numel() for k in py_key]

    if to_float:
        warnings.warn('Note: the "to_float" is True, you need to '
                      'ensure that the behavior is reasonable.')
        flatten_tensor = torch.cat(
            [py_dict[k].flatten().float() for k in py_key])
    else:
        flatten_tensor = torch.cat([py_dict[k].flatten() for k in py_key])

    dist.all_reduce(flatten_tensor, op=dist.ReduceOp.SUM)
    if op == 'mean':
        flatten_tensor /= world_size

    split_tensors = [
        x.reshape(shape) for x, shape in zip(
            torch.split(flatten_tensor, tensor_numels), tensor_shapes)
    ]
    out_dict = {k: v for k, v in zip(py_key, split_tensors)}
    if isinstance(py_dict, OrderedDict):
        out_dict = OrderedDict(out_dict)
    return out_dict


def sync_random_seed(seed=None, device='cuda'):
    """确保不同rank共享相同的种子。
    
    所有worker都必须调用此函数，否则会死锁。
    此方法通常用于DistributedSampler，因为种子应该在分布式组的所有进程中保持一致。
    
    在分布式采样中，不同的rank应该采样数据集中的非重叠数据。
    因此，此函数用于确保每个rank基于相同种子以相同顺序打乱数据索引。
    然后不同的rank可以使用不同的索引从相同的数据列表中选择非重叠数据。
    
    Args:
        seed (int, Optional): 种子。默认为None
        device (str): 种子将放置的设备。默认为'cuda'
    
    Returns:
        int: 要使用的种子
    """
    if seed is None:
        seed = np.random.randint(2**31)
    assert isinstance(seed, int)

    rank, world_size = get_dist_info()

    if world_size == 1:
        return seed

    if rank == 0:
        random_num = torch.tensor(seed, dtype=torch.int32, device=device)
    else:
        random_num = torch.tensor(0, dtype=torch.int32, device=device)
    dist.broadcast(random_num, src=0)
    return random_num.item()


def get_rank(group: Optional[dist.ProcessGroup] = None) -> int:
    """获取当前进程的rank。
    
    Args:
        group (ProcessGroup, optional): 进程组。默认为None
    
    Returns:
        int: 当前进程的rank
    """
    if not (dist.is_available() and dist.is_initialized()):
        return 0
    return dist.get_rank(group)


def get_world_size(group: Optional[dist.ProcessGroup] = None) -> int:
    """获取进程总数。
    
    Args:
        group (ProcessGroup, optional): 进程组。默认为None
    
    Returns:
        int: 进程总数
    """
    if not (dist.is_available() and dist.is_initialized()):
        return 1
    return dist.get_world_size(group)


def is_distributed() -> bool:
    """检查是否在分布式环境中。
    
    Returns:
        bool: 是否在分布式环境中
    """
    return dist.is_available() and dist.is_initialized()


def is_main_process() -> bool:
    """检查当前进程是否为主进程（rank=0）。
    
    Returns:
        bool: 是否为主进程
    """
    return get_rank() == 0


def barrier():
    """同步所有进程。
    
    在分布式环境中，所有进程会在此处等待，直到所有进程都到达此点。
    """
    if is_distributed():
        dist.barrier()


def broadcast(tensor, src=0, group=None):
    """广播张量到所有进程。
    
    Args:
        tensor: 要广播的张量
        src: 源进程rank。默认为0
        group: 进程组。默认为None
    
    Returns:
        torch.Tensor: 广播后的张量
    """
    if is_distributed():
        dist.broadcast(tensor, src=src, group=group)
    return tensor


def all_gather(tensor, group=None):
    """从所有进程收集张量。
    
    Args:
        tensor: 要收集的张量
        group: 进程组。默认为None
    
    Returns:
        list[torch.Tensor]: 收集到的张量列表
    """
    if not is_distributed():
        return [tensor]
    
    world_size = get_world_size(group)
    tensor_list = [torch.zeros_like(tensor) for _ in range(world_size)]
    dist.all_gather(tensor_list, tensor, group=group)
    return tensor_list


def gather(tensor, dst=0, group=None):
    """将张量收集到指定进程。
    
    Args:
        tensor: 要收集的张量
        dst: 目标进程rank。默认为0
        group: 进程组。默认为None
    
    Returns:
        list[torch.Tensor]: 收集到的张量列表（仅在目标进程中）
    """
    if not is_distributed():
        return [tensor]
    
    rank = get_rank(group)
    world_size = get_world_size(group)
    
    if rank == dst:
        tensor_list = [torch.zeros_like(tensor) for _ in range(world_size)]
        dist.gather(tensor, tensor_list, dst=dst, group=group)
        return tensor_list
    else:
        dist.gather(tensor, dst=dst, group=group)
        return None


def scatter(tensor_list, tensor, src=0, group=None):
    """将张量列表分发到所有进程。
    
    Args:
        tensor_list: 要分发的张量列表
        tensor: 接收张量
        src: 源进程rank。默认为0
        group: 进程组。默认为None
    """
    if is_distributed():
        dist.scatter(tensor, tensor_list, src=src, group=group)
    else:
        tensor.copy_(tensor_list[0])


def reduce(tensor, dst=0, op=dist.ReduceOp.SUM, group=None):
    """将张量归约到指定进程。
    
    Args:
        tensor: 要归约的张量
        dst: 目标进程rank。默认为0
        op: 归约操作。默认为SUM
        group: 进程组。默认为None
    """
    if is_distributed():
        dist.reduce(tensor, dst=dst, op=op, group=group)


def all_reduce(tensor, op=dist.ReduceOp.SUM, group=None):
    """在所有进程间归约张量。
    
    Args:
        tensor: 要归约的张量
        op: 归约操作。默认为SUM
        group: 进程组。默认为None
    """
    if is_distributed():
        dist.all_reduce(tensor, op=op, group=group) 