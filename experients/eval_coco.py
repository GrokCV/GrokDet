"""Run a single official detector on COCO val2017 with GrokDet's Jittor backend."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ['GROKDET_BACKEND'] = 'jittor'
os.environ['NVIDIA_TF32_OVERRIDE'] = '0'
CONFIGS = {
    'faster_rcnn': 'faster_rcnn/faster-rcnn_r50_fpn_1x_coco.py',
    'retinanet': 'retinanet/retinanet_r50_fpn_1x_coco.py',
    'fcos': 'fcos/fcos_r50-caffe_fpn_gn-head_1x_coco.py',
    'dino': 'dino/dino-4scale_r50_8xb2-12e_coco.py',
    'grounding_dino': 'grounding_dino/grounding_dino_swin-t_finetune_16xb2_1x_coco.py',
}
METRICS = ['box AP', 'AP50', 'AP75', 'AP_S', 'AP_M', 'AP_L']
COCO_VAL_SHA256 = 'e8c7f7908f1d7278341fae127d0da654f102f11bd7b21d8aeefa635b8c810b6f'


def source_digest():
    digest = hashlib.sha256()
    files = sorted((ROOT / 'models_jt').rglob('*.py'))
    files.extend([Path(__file__), ROOT / 'datasets/numpy_transforms.py',
                  ROOT / 'backends/jittor_backend.py'])
    for file in files:
        digest.update(file.relative_to(ROOT).as_posix().encode())
        digest.update(file.read_bytes().replace(b'\r\n', b'\n'))
    return digest.hexdigest()


def image_detections(model, item, category_ids):
    sample = model.test_step({key: [val] for key, val in item.items()})[0]
    image_id = int(sample.img_id)
    pred = sample.pred_instances
    rows = []
    for box, score, label in zip(pred.bboxes, pred.scores, pred.labels):
        x, y, x2, y2 = map(float, box)
        rows.append(dict(image_id=image_id, category_id=int(category_ids[int(label)]),
                         bbox=[x, y, x2-x, y2-y], score=float(score)))
    return image_id, json.dumps(rows, allow_nan=False, separators=(',', ':'))


def export_detections(db, results_path):
    ids, has_detections = [], False
    with results_path.open('w') as dest:
        dest.write('[\n')
        for image_id, payload in db.execute('SELECT image_id, payload FROM images ORDER BY idx'):
            ids.append(image_id)
            if payload != '[]':
                if has_detections:
                    dest.write(',\n')
                dest.write(payload[1:-1])
                has_detections = True
        dest.write('\n]\n')
    return ids, has_detections


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', choices=CONFIGS)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--coco-root', type=Path, required=True,
                        help='Parent of val2017 and annotations/instances_val2017.json')
    parser.add_argument('--output', type=Path, help='New run directory')
    parser.add_argument('--resume', action='store_true', help='Resume an interrupted --output directory')
    parser.add_argument('--vocab', type=Path, help='Local bert-base-uncased vocab.txt')
    parser.add_argument('--limit', type=int, help='Smoke test on the first N images')
    args = parser.parse_args()
    if args.limit is not None and not 1 <= args.limit <= 5000:
        parser.error('--limit must be between 1 and 5000')

    if args.resume and not args.output:
        parser.error('--resume requires --output')

    import jittor as jt
    from mmengine.config import Config
    from models_jt.checkpoint import load_official, sha256
    from pycocotools.coco import COCO
    from coco_bbox_eval import evaluate_bbox
    from utils.builder import build_dataset, build_model

    if not jt.has_cuda:
        raise RuntimeError('A working Jittor CUDA installation is required')
    jt.flags.use_cuda = 1
    cfg = Config.fromfile(str(ROOT / 'configs' / CONFIGS[args.model]))
    if args.vocab:
        cfg.model.vocab_path = str(args.vocab.resolve())
    dataset_cfg = cfg.test_dataloader.dataset
    dataset_cfg.data_root = str(args.coco_root.resolve())
    ann_path = args.coco_root / dataset_cfg.ann_file
    if sha256(ann_path) != COCO_VAL_SHA256:
        raise ValueError(f'Expected the official COCO val2017 annotations at {ann_path}')
    dataset = build_dataset(dataset_cfg)
    if len(dataset) != 5000:
        raise ValueError(f'Expected 5000 validation images, got {len(dataset)}')
    print(f'Building {args.model} and verifying {args.checkpoint.name}', flush=True)
    model = build_model(cfg.model)
    weights = load_official(model, args.checkpoint)['meta']
    print(f'Loaded {weights["parameters_loaded"]} parameter tensors', flush=True)
    model.eval()
    out = args.output or ROOT / 'experients' / 'runs' / args.model / time.strftime('%Y%m%d-%H%M%S')
    out.mkdir(parents=True, exist_ok=args.resume)
    count = args.limit or len(dataset)
    run = dict(model=args.model, config=CONFIGS[args.model], checkpoint=args.checkpoint.name,
               **weights, jittor_version=jt.__version__, requested_images=count,
               annotation_sha256=COCO_VAL_SHA256, nvidia_tf32_override=os.environ['NVIDIA_TF32_OVERRIDE'],
               gpu=subprocess.check_output(['nvidia-smi', '--query-gpu=name,driver_version',
                                            '--format=csv,noheader'], text=True).strip())
    run.update(source_sha256=source_digest(),
               config_sha256=hashlib.sha256(cfg.pretty_text.encode()).hexdigest())
    if args.model == 'grounding_dino':
        run['vocab_sha256'] = sha256(model._vocab)
    manifest = out / 'environment.json'
    if args.resume:
        if json.loads(manifest.read_bytes()) != run:
            raise ValueError('Environment, configuration, weights or implementation differ from the saved run')
    else:
        manifest.write_text(json.dumps(run, indent=2))
    db = sqlite3.connect(out / 'progress.sqlite3')
    db.execute('CREATE TABLE IF NOT EXISTS images (idx INTEGER PRIMARY KEY, image_id INTEGER UNIQUE, payload TEXT)')
    start = time.monotonic()
    completed = {r[0] for r in db.execute('SELECT idx FROM images')}
    with jt.no_grad():
        for i in range(count):
            if i in completed:
                continue
            image_id, payload = image_detections(model, dataset[i], dataset.cat_ids)
            db.execute('INSERT INTO images VALUES (?, ?, ?)', (i, image_id, payload))
            if i < 3 or (i + 1) % 25 == 0 or i + 1 == count:
                db.commit()
                print(f'{args.model} {i+1}/{count} ({time.monotonic()-start:.1f}s)', flush=True)
    results_path = out / 'detections.json'
    ids, _ = export_detections(db, results_path)
    if len(ids) != count:
        raise RuntimeError(f'Expected {count} unique validation images, found {len(ids)}')
    (out / 'image_ids.json').write_text(json.dumps(ids))
    del model, dataset
    gc.collect()
    jt.clean()
    coco = COCO(str(ann_path))
    payloads = db.execute('SELECT payload FROM images ORDER BY idx')
    stats = evaluate_bbox(coco, ids, (json.loads(row[0]) for row in payloads))
    db.close()
    report = dict(**run, scope='full' if count == 5000 else 'subset',
                  image_count=count, resumed_images=len(completed), seconds_this_invocation=time.monotonic()-start,
                  raw_ap=dict(zip(METRICS, stats[:6].tolist())),
                  metrics={key: 100 * float(f'{value:.3f}') for key, value in zip(METRICS, stats[:6])})
    (out / 'metrics.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
