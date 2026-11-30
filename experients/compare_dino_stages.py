"""Compare intermediate Jittor DINO outputs with the GrokDet PyTorch implementation.

Run the 'reference' command in the GrokDet PyTorch environment and 'compare'
in the Jittor environment. Both commands operate on the same official weight.
The fixed 320x256 input keeps the diagnostic small while preserving 900 queries.
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
CONFIG = ROOT / 'configs/dino/dino-4scale_r50_8xb2-12e_coco.py'


def reference(args, cfg):
    import cv2
    import torch
    from structures import DetDataSample
    from utils.builder import build_model
    from models_jt.checkpoint import RELEASES, sha256

    if sha256(args.checkpoint) != RELEASES['DINO']:
        raise ValueError('Expected the official 55b2bba2 DINO R50 checkpoint')
    model = build_model(cfg.model).eval()
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    model.load_state_dict(state['state_dict'], strict=True)
    del state
    image = cv2.imread(str(args.image))
    if image is None:
        raise ValueError(f'Could not read {args.image}')
    rgb = cv2.resize(image[:, :, ::-1], (320, 256)).astype(np.float32)
    mean = np.array(cfg.model.data_preprocessor.mean, dtype=np.float32)
    std = np.array(cfg.model.data_preprocessor.std, dtype=np.float32)
    image_tensor = np.ascontiguousarray(((rgb - mean) / std).transpose(2, 0, 1)[None])
    sample = DetDataSample(metainfo=dict(img_shape=(256, 320), batch_input_shape=(256, 320)))
    with torch.inference_mode():
        features = model.extract_feat(torch.from_numpy(image_tensor))
        enc_input, dec_input = model.pre_transformer(features, [sample])
        enc_output = model.forward_encoder(**enc_input)
        decoder_init, _ = model.pre_decoder(**enc_output)
        dec_input.update(decoder_init)
        output = model.forward_decoder(**dec_input)
        logits, boxes = model.bbox_head(**output)
    arrays = {f'neck_{i}': feature.numpy() for i, feature in enumerate(features)}
    arrays.update(value=enc_input['feat'].numpy(), position=enc_input['feat_pos'].numpy(),
                  encoded=enc_output['memory'].numpy(), proposal_boxes=decoder_init['reference_points'].numpy(),
                  logits=logits[-1].numpy(), boxes=boxes[-1].numpy(), image_tensor=image_tensor,
                  image_sha256=hashlib.sha256(args.image.read_bytes()).hexdigest())
    with args.reference.open('xb') as stream:
        np.savez_compressed(stream, **arrays)


def compare(args, cfg):
    import jittor as jt
    from models_jt.checkpoint import load_official
    from models_jt.dino_transformer import prepare_pyramid, select_proposals
    from utils.builder import build_model

    jt.flags.use_cuda = int(args.device == 'cuda')
    model = build_model(cfg.model)
    info = load_official(model, args.checkpoint)['meta']
    model.eval()
    errors = {}
    with np.load(args.reference) as data, jt.no_grad():
        def record(key, x):
            actual = x.numpy()
            if actual.shape != data[key].shape:
                raise ValueError(f'{key} shape {actual.shape} differs from {data[key].shape}')
            diff = np.abs(actual - data[key])
            if not np.isfinite(diff).all():
                raise ValueError(f'Non-finite values in {key}')
            errors[key] = dict(mean_abs=float(diff.mean()), p99_abs=float(np.quantile(diff, .99)),
                               max_abs=float(diff.max()))

        features = model.neck(model.backbone(jt.array(data['image_tensor'])))
        for i, feature in enumerate(features):
            record(f'neck_{i}', feature)
        value, pos, shapes, refs, proposals, valid = prepare_pyramid(features, model.level_embed)
        record('value', value)
        record('position', pos)
        memory = model.encoder(value, pos, shapes, refs)
        record('encoded', memory)
        valid_memory = jt.where(valid, memory, 0.)
        projected = model.memory_trans_norm(model.memory_trans_fc(valid_memory))
        scores = model.bbox_head.cls_branches[-1](projected)
        offsets = model.bbox_head.reg_branches[-1](projected)
        initial_boxes = select_proposals(scores, offsets + proposals, model.num_queries)
        record('proposal_boxes', initial_boxes)
        logits, boxes = model.decoder(model.query_embedding.weight.unsqueeze(0), memory,
                                      shapes, initial_boxes, model.bbox_head)
        record('logits', logits)
        record('boxes', boxes)
        image_hash = str(data['image_sha256'])
    print(json.dumps(dict(device=args.device, image_sha256=image_hash, checkpoint=info,
                          stage_errors=errors), indent=2, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('reference', 'compare'))
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--reference', required=True, type=Path, help='Intermediate tensors in NPZ format')
    parser.add_argument('--image', type=Path, help='Input image for the reference command')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda', help='Jittor device for compare')
    args = parser.parse_args()
    if args.command == 'reference' and args.image is None:
        parser.error('reference requires --image')
    os.environ['GROKDET_BACKEND'] = 'jittor' if args.command == 'compare' else 'pytorch'
    from mmengine.config import Config
    cfg = Config.fromfile(str(CONFIG))
    (reference if args.command == 'reference' else compare)(args, cfg)


if __name__ == '__main__':
    main()
