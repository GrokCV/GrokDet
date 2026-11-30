"""Map MMDetection's official detector state dictionaries to native Jittor."""
import hashlib
import re
from pathlib import Path

import numpy as np


# The legacy PyTorch serializer may require pickle. Only deserialize the five
# exact release artifacts used by this backend.
RELEASES = {
    'FasterRCNN': '047c8118fc5ca88ba5ae1fab72f2cd6b070501fe3af2f3cba5cfa9a89b44b03e',
    'RetinaNet': 'c2398f9ec0843ed9a29e72d7a788741abbf2b4250e64f8f793092eaecaa0ab4f',
    'FCOS': '821213aad703a60f243b8da533391459d924eddd2c1a89fa11ff23ddf308b6b0',
    'DINO': '55b2bba264ac6ea4d006ce7597fd265c778495f0c4988530f967eee13e2f2d59',
    'GroundingDINO': '5f234b20442d12715cf1bf8ddd708e186eda7a378b531c644be8ccd46caedf00',
}

GROUNDING_PRETRAIN_URL = (
    'https://download.openmmlab.com/mmdetection/v3.0/grounding_dino/'
    'groundingdino_swint_ogc_mmdet-822d7e9d.pth')
GROUNDING_PRETRAIN_SHA256 = '822d7e9db9ce6ff2119b72dc6e78606a1b0a2c307234798adf0cab50f1b424e3'


def grounding_pretrain_path():
    """Cache the release selected by the upstream COCO fine-tuning config."""
    from torch.hub import download_url_to_file, get_dir

    directory = Path(get_dir()) / 'checkpoints'
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / GROUNDING_PRETRAIN_URL.rsplit('/', 1)[-1]
    if not path.is_file() or sha256(path) != GROUNDING_PRETRAIN_SHA256:
        download_url_to_file(GROUNDING_PRETRAIN_URL, str(path), hash_prefix=GROUNDING_PRETRAIN_SHA256)
    return path


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def _target_key(key, detector):
    if detector != 'GroundingDINO' and key.startswith('backbone.'):
        return 'backbone.net.' + key[len('backbone.'):]
    if detector in ('FasterRCNN', 'RetinaNet', 'FCOS') and key.startswith('neck.'):
        return key.replace('.conv.', '.')
    if detector == 'FCOS':
        layer = re.fullmatch(r'bbox_head\.(cls|reg)_convs\.(\d+)\.(conv|gn)\.(weight|bias)', key)
        if layer:
            tower, idx, module, field = layer.groups()
            return f'bbox_head.{tower}_tower.{3 * int(idx) + (module == "gn")}.{field}'
        for src, dst in [('conv_cls', 'cls'), ('conv_reg', 'reg'), ('conv_centerness', 'center')]:
            key = key.replace('bbox_head.' + src + '.', 'bbox_head.' + dst + '.')
    return key


def load_official(model, filename, *, digest=None, pretraining=False):
    import torch

    detector = type(model).__name__
    digest = digest or sha256(filename)
    expected = GROUNDING_PRETRAIN_SHA256 if pretraining and detector == 'GroundingDINO' else RELEASES.get(detector)
    if expected != digest:
        raise ValueError(f'Checkpoint SHA-256 does not match {detector}: {digest}')
    checkpoint = torch.load(filename, map_location='cpu', weights_only=pretraining)
    source = dict(checkpoint.get('state_dict', checkpoint))
    if pretraining:
        # The source BERT pooler is unused for COCO token-level grounding.
        for field in ('weight', 'bias'):
            source.pop('language_model.language_backbone.body.model.pooler.dense.' + field)
    if detector == 'FCOS':
        source['bbox_head.scales'] = torch.stack(
            [source.pop(f'bbox_head.scales.{i}.scale').reshape(()) for i in range(5)])
    target = model.state_dict()
    converted = {}
    for key, tensor in source.items():
        name = _target_key(key, detector)
        if key.endswith('.num_batches_tracked') and name not in target:
            continue
        if name not in target or name in converted:
            raise ValueError(f'Unexpected or duplicate official parameter: {key} -> {name}')
        array = tensor.detach().cpu().numpy()
        if array.ndim == 0 and tuple(target[name].shape) == (1,):
            array = np.atleast_1d(array)
        if tuple(target[name].shape) != array.shape:
            raise ValueError(f'{name}: expected {tuple(target[name].shape)}, got {array.shape}')
        converted[name] = array
    missing = set(target) - set(converted)
    initialized = set()
    if pretraining:
        initialized.add('dn_query_generator.label_embedding.weight')
        initialized.update(f'bbox_head.cls_branches.{i}.log_scale' for i in range(7))
    if missing != initialized:
        raise ValueError(f'Unexpected difference between checkpoint and model: {sorted(missing ^ initialized)}')
    model.load_parameters(converted)
    meta = {'sha256': digest, 'parameters_loaded': len(converted)}
    if initialized:
        meta['initialized_parameters'] = sorted(initialized)
    return {'meta': meta}
