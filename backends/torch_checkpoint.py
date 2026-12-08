"""Read torch.save state dictionaries into NumPy without importing torch.

Unlike Jittor's flat legacy reader, this preserves nested checkpoint metadata,
tensor storage offsets and strides, in both legacy and ZIP files.
"""
import io
import pickle
import struct
from zipfile import ZipFile

import numpy as np

MAGIC_NUMBER = 0x1950a86a20f9469cfc6c
_STORAGE_DTYPES = dict(DoubleStorage='float64',
                       FloatStorage='float32',
                       HalfStorage='float16',
                       LongStorage='int64',
                       IntStorage='int32',
                       ShortStorage='int16',
                       CharStorage='int8',
                       ByteStorage='uint8',
                       BoolStorage='bool',
                       BFloat16Storage='bfloat16',
                       ComplexFloatStorage='complex64',
                       ComplexDoubleStorage='complex128')
_TENSOR_DTYPES = {
    *_STORAGE_DTYPES.values(), 'uint16', 'uint32', 'uint64'
}


def _numpy_dtype(name, byteorder):
    # Keep the BF16 tag distinct from real uint16 tensors rebuilt by v3.
    dtype = (np.dtype('uint16', metadata={'torch_dtype': 'bfloat16'})
             if name == 'bfloat16' else np.dtype(name))
    return dtype.newbyteorder(byteorder)


def _rebuild_tensor(storage, offset, size, stride, *args):
    return np.ndarray(tuple(size),
                      dtype=storage.dtype,
                      buffer=storage,
                      offset=offset * storage.itemsize,
                      strides=tuple(s * storage.itemsize for s in stride))


def _rebuild_parameter(data, *args):
    return data


def _rebuild_tensor_v3(storage, offset, size, stride, requires_grad,
                       backward_hooks, dtype, metadata=None):
    # v3 serializes raw bytes; offsets and strides are still in dtype elements.
    return _rebuild_tensor(storage.view(dtype), offset, size, stride)


class _Unpickler(pickle.Unpickler):

    def __init__(self, handle, storages, byteorder, archive=None, prefix=''):
        super().__init__(handle, encoding='utf-8')
        self.storages, self.byteorder = storages, byteorder
        self.archive, self.prefix = archive, prefix

    def find_class(self, module, name):
        if module in ('torch', 'torch.storage') and name == 'UntypedStorage':
            return np.dtype('uint8')
        if module == 'torch':
            if name == 'Size':
                return tuple
            if name in _STORAGE_DTYPES:
                return _numpy_dtype(_STORAGE_DTYPES[name], self.byteorder)
            if name in _TENSOR_DTYPES:
                return _numpy_dtype(name, self.byteorder)
        if module == 'torch._utils':
            if name in ('_rebuild_tensor', '_rebuild_tensor_v2'):
                return _rebuild_tensor
            if name == '_rebuild_tensor_v3':
                return _rebuild_tensor_v3
            if name in ('_rebuild_parameter', '_rebuild_parameter_with_state'):
                return _rebuild_parameter
        return super().find_class(module, name)

    def persistent_load(self, saved_id):
        kind, *data = saved_id
        if kind not in ('storage', b'storage'):
            raise ValueError(f'Unsupported legacy checkpoint record: {kind}')
        dtype, key, location, size, *view_info = data
        view = view_info[0] if view_info else None
        if key not in self.storages:
            self.storages[key] = (np.frombuffer(
                self.archive.read(self.prefix + 'data/' +
                                  key), dtype=dtype).copy() if self.archive
                                  else np.empty(size, dtype=dtype))
        storage = self.storages[key]
        if view is not None:
            view_key, offset, view_size = view
            self.storages[view_key] = storage[offset:offset + view_size]
            return self.storages[view_key]
        return storage


def _convert_bfloat16(value):
    if (isinstance(value, np.ndarray)
            and (value.dtype.metadata or {}).get('torch_dtype') == 'bfloat16'):
        return (value.astype(np.uint32) << 16).view(np.float32)
    if isinstance(value, dict):
        for key in value:
            value[key] = _convert_bfloat16(value[key])
    elif isinstance(value, list):
        value = [_convert_bfloat16(item) for item in value]
    elif isinstance(value, tuple):
        value = tuple(_convert_bfloat16(item) for item in value)
    return value


def load_torch_checkpoint(filename, zip_format=False):
    if zip_format:
        with ZipFile(filename) as archive:
            records = [
                name for name in archive.namelist()
                if name.endswith('/data.pkl')
            ]
            if len(records) != 1:
                raise ValueError(
                    'Expected one data.pkl in PyTorch checkpoint ZIP')
            prefix = records[0][:-len('data.pkl')]
            byteorder = (archive.read(prefix +
                                      'byteorder').decode() if prefix +
                         'byteorder' in archive.namelist() else 'little')
            checkpoint = _Unpickler(io.BytesIO(archive.read(records[0])), {},
                                    '<' if byteorder == 'little' else '>',
                                    archive, prefix).load()
        return _convert_bfloat16(checkpoint)
    with open(filename, 'rb') as handle:
        if pickle.load(handle) != MAGIC_NUMBER or pickle.load(handle) != 1001:
            raise ValueError('Unsupported legacy PyTorch checkpoint header')
        info = pickle.load(handle)
        byteorder = '<' if info['little_endian'] else '>'
        storages = {}
        checkpoint = _Unpickler(handle, storages, byteorder).load()
        keys = pickle.load(handle)
        for key in keys:
            storage = storages[key]
            count = struct.unpack(byteorder + 'q', handle.read(8))[0]
            if count != storage.size:
                raise ValueError(
                    f'Invalid storage size for {key}: {count} != {storage.size}'
                )
            payload = handle.read(storage.nbytes)
            if len(payload) != storage.nbytes:
                raise ValueError('Truncated legacy PyTorch checkpoint')
            storage[:] = np.frombuffer(payload, dtype=storage.dtype)
    return _convert_bfloat16(checkpoint)
