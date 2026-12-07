"""Convert PyTorch / MMDetection checkpoints into native Jittor ``.pkl`` files.

Two-step workflow that keeps PyTorch and Jittor environments decoupled:

1. In a PyTorch environment:
   ``python -m tools.convert_checkpoint export model.pth model.npz``

2. In a Jittor environment:
   ``GROKDET_BACKEND=jittor python -m tools.convert_checkpoint convert model.npz model.pkl --config cfg.py``

Note: Jittor's ``load_checkpoint`` can also load aligned PyTorch ``.pth``
checkpoints directly via ``jt.load`` without requiring PyTorch.
"""

import argparse
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np


def file_sha256(path: Path) -> str:
    with path.open('rb') as stream:
        if hasattr(hashlib, 'file_digest'):
            return hashlib.file_digest(stream, 'sha256').hexdigest()
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(4 << 20), b''):
            digest.update(chunk)
        return digest.hexdigest()


def export(source: Path, destination: Path) -> None:
    import torch

    try:
        checkpoint = torch.load(source, map_location='cpu', weights_only=True)
    except Exception:
        # Legacy MMDetection v2 checkpoints may include non-tensor metadata.
        checkpoint = torch.load(source, map_location='cpu', weights_only=False)
    state = checkpoint.get('state_dict', checkpoint)
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez(destination, **{key: value.detach().cpu().numpy() for key, value in state.items()})
    print(f'Exported {len(state)} tensors from SHA-256 {file_sha256(source)}')


def convert(config: Path, source: Path, destination: Path, *, allow_missing: bool = False) -> None:
    from mmengine.config import Config
    from utils.builder import build_model

    model = build_model(Config.fromfile(str(config)).model)
    expected = model.state_dict()

    converted, mapped, ignored = {}, {}, []
    with np.load(source, allow_pickle=False) as tensors:
        for key in tensors.files:
            if key not in expected and (
                    key.endswith('.num_batches_tracked')
                    or key.startswith('language_model.language_backbone.body.model.pooler.')):
                ignored.append(key)
                continue
            if key not in expected or key in converted:
                raise ValueError(f'Unexpected or duplicate parameter {key}')
            value = tensors[key]
            param = expected[key]
            if value.ndim == 0 and tuple(param.shape) == (1,):
                value = np.atleast_1d(value)
            if tuple(param.shape) != value.shape:
                raise ValueError(
                    f'{key}: expected shape {tuple(param.shape)}, got {value.shape}')
            if str(param.dtype) != str(value.dtype):
                value = value.astype(str(param.dtype))
            converted[key] = value
            mapped[key] = key

    missing = sorted(expected.keys() - converted.keys())
    if missing and not allow_missing:
        raise ValueError(
            f'Missing Jittor parameters ({len(missing)}): {missing[:10]}. '
            'Pass --allow-missing when converting partial pretraining checkpoints.')

    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open('wb') as stream:
        pickle.dump({'state_dict': converted}, stream, protocol=pickle.HIGHEST_PROTOCOL)
    report = dict(
        model=type(model).__name__,
        tensors=len(converted),
        ignored=ignored,
        missing=missing,
        mapping=mapped,
        intermediate_sha256=file_sha256(source),
        converted_sha256=file_sha256(destination))
    destination.with_suffix('.json').write_text(json.dumps(report, indent=2) + '\n')
    print(f'Converted {len(converted)} tensors for {type(model).__name__} '
          f'(ignored={len(ignored)}, missing={len(missing)})')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest='command', required=True)

    exp = subparsers.add_parser('export', help='Export a PyTorch .pth checkpoint to .npz')
    exp.add_argument('source', type=Path)
    exp.add_argument('destination', type=Path)

    conv = subparsers.add_parser('convert', help='Convert .npz tensors to a Jittor .pkl checkpoint')
    conv.add_argument('source', type=Path)
    conv.add_argument('destination', type=Path)
    conv.add_argument('--config', type=Path, required=True)
    conv.add_argument('--allow-missing', action='store_true',
                      help='Allow parameters absent from partial pretraining checkpoints')

    args = parser.parse_args()
    if args.command == 'export':
        export(args.source, args.destination)
    else:
        convert(args.config, args.source, args.destination, allow_missing=args.allow_missing)


if __name__ == '__main__':
    main()
