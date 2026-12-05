"""Convert PyTorch / MMDetection checkpoints into native Jittor ``.pkl`` files.

Two-step workflow that keeps PyTorch and Jittor environments decoupled:

1. In a PyTorch environment:
   ``python -m tools.convert_checkpoint export model.pth model.npz``

2. In a Jittor environment:
   ``GROKDET_BACKEND=jittor python -m tools.convert_checkpoint convert model.npz model.pkl --config cfg.py``
"""

import argparse
import hashlib
import json
import pickle
import re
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


def _map_key(key: str, *, has_backbone_net: bool, is_fcos: bool) -> str:
    if has_backbone_net and key.startswith('backbone.'):
        key = 'backbone.net.' + key[len('backbone.'):]
    key = re.sub(r'^(neck\.(?:fpn|lateral)_convs\.\d+)\.conv\.', r'\1.', key)
    if is_fcos:
        match = re.fullmatch(
            r'bbox_head\.(cls|reg)_convs\.(\d+)\.(conv|gn)\.(weight|bias)', key)
        if match:
            tower, idx, module, field = match.groups()
            return f'bbox_head.{tower}_tower.{3 * int(idx) + (module == "gn")}.{field}'
        for src, dst in (('conv_cls', 'cls'), ('conv_reg', 'reg'), ('conv_centerness', 'center')):
            key = key.replace(f'bbox_head.{src}.', f'bbox_head.{dst}.')
    return key


def convert(config: Path, source: Path, destination: Path, *, allow_missing: bool = False) -> None:
    from mmengine.config import Config
    from utils.builder import build_model

    model = build_model(Config.fromfile(str(config)).model)
    expected = model.state_dict()
    has_backbone_net = any(k.startswith('backbone.net.') for k in expected)
    is_fcos = any(k.startswith('bbox_head.cls_tower.') for k in expected)

    converted, mapped, ignored = {}, {}, []
    fcos_scales = {}
    with np.load(source, allow_pickle=False) as tensors:
        for old_key in tensors.files:
            if is_fcos:
                scale_match = re.fullmatch(r'bbox_head\.scales\.(\d+)\.scale', old_key)
                if scale_match:
                    fcos_scales[int(scale_match.group(1))] = tensors[old_key].reshape(())
                    continue
            key = _map_key(old_key, has_backbone_net=has_backbone_net, is_fcos=is_fcos)
            if key not in expected and (
                    key.endswith('.num_batches_tracked')
                    or old_key.startswith('language_model.language_backbone.body.model.pooler.')):
                ignored.append(old_key)
                continue
            if key not in expected or key in converted:
                raise ValueError(f'Unexpected or duplicate parameter {old_key} -> {key}')
            value = tensors[old_key]
            param = expected[key]
            if value.ndim == 0 and tuple(param.shape) == (1,):
                value = np.atleast_1d(value)
            if tuple(param.shape) != value.shape:
                raise ValueError(
                    f'{old_key} -> {key}: expected shape {tuple(param.shape)}, got {value.shape}')
            if str(param.dtype) != str(value.dtype):
                value = value.astype(str(param.dtype))
            converted[key] = value
            mapped[old_key] = key

    if fcos_scales:
        if 'bbox_head.scales' not in expected:
            raise ValueError('Found FCOS scale entries but model has no bbox_head.scales')
        num_scales = expected['bbox_head.scales'].shape[0]
        if set(fcos_scales) != set(range(num_scales)):
            raise ValueError(f'Expected FCOS scales 0..{num_scales - 1}, got {sorted(fcos_scales)}')
        converted['bbox_head.scales'] = np.stack(
            [fcos_scales[i] for i in range(num_scales)]).astype(str(expected['bbox_head.scales'].dtype))
        mapped['bbox_head.scales.*.scale'] = 'bbox_head.scales'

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
