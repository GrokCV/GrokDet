"""Convert GrokDet PyTorch segmentation checkpoints using independent backends."""

import argparse
import hashlib
import json
import pickle
import re
from pathlib import Path

import numpy as np


def file_sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest() if hasattr(
            hashlib, 'file_digest') else _stream_sha256(stream)


def _stream_sha256(stream):
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b''):
        digest.update(chunk)
    return digest.hexdigest()


def export(source, destination):
    import torch

    checkpoint = torch.load(source, map_location='cpu', weights_only=True)
    state = checkpoint.get('state_dict', checkpoint)
    np.savez(destination, **{key: value.detach().numpy()
                             for key, value in state.items()})
    print(f'Exported {len(state)} tensors from SHA-256 {file_sha256(source)}')


def target_key(key):
    if key.startswith('backbone.'):
        return 'backbone.net.' + key[len('backbone.'):]
    return re.sub(r'^(neck\.(?:fpn|lateral)_convs\.\d+)\.conv\.', r'\1.', key)


def convert(config, source, destination):
    from mmengine.config import Config
    from utils.builder import build_model

    expected = build_model(Config.fromfile(str(config)).model).state_dict()
    converted, mapped, ignored = {}, {}, []
    with np.load(source, allow_pickle=False) as tensors:
        for old_key in tensors.files:
            key = target_key(old_key)
            if key not in expected and key.endswith('.num_batches_tracked'):
                ignored.append(old_key)
                continue
            if key not in expected or key in converted:
                raise ValueError(f'Unexpected or duplicate parameter {old_key} -> {key}')
            value = tensors[old_key]
            param = expected[key]
            if tuple(param.shape) != value.shape or str(param.dtype) != str(value.dtype):
                raise ValueError(f'{old_key} -> {key}: expected {param.shape}, '
                                 f'{param.dtype}; got {value.shape}, {value.dtype}')
            converted[key] = value
            mapped[old_key] = key
    missing = sorted(expected.keys() - converted.keys())
    if missing:
        raise ValueError(f'Missing Jittor parameters: {missing}')
    with destination.open('wb') as stream:
        pickle.dump({'state_dict': converted}, stream)
    report = dict(tensors=len(converted), ignored=ignored, mapping=mapped,
                  intermediate_sha256=file_sha256(source),
                  converted_sha256=file_sha256(destination))
    destination.with_suffix('.json').write_text(json.dumps(report, indent=2) + '\n')
    print(f'Converted {len(converted)} tensors, skipped {len(ignored)} BatchNorm counters')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest='command', required=True)
    for command in ('export', 'convert'):
        subparser = subparsers.add_parser(command)
        subparser.add_argument('source', type=Path)
        subparser.add_argument('destination', type=Path)
        if command == 'convert':
            subparser.add_argument('--config', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'export':
        export(args.source, args.destination)
    else:
        convert(args.config, args.source, args.destination)


if __name__ == '__main__':
    main()
