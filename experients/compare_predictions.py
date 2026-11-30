"""Compare Jittor COCO detections to a trusted GrokDet PyTorch prediction dump."""

import argparse
from contextlib import closing
import json
from pathlib import Path
import pickle
import sqlite3

import numpy as np
from scipy.optimize import linear_sum_assignment


def _overlap(a, b):
    lo = np.maximum(a[:, None, :2], b[None, :, :2])
    hi = np.minimum(a[:, None, 2:], b[None, :, 2:])
    intersection = np.maximum(hi - lo, 0.).prod(axis=2)
    areas_a = (a[:, 2:] - a[:, :2]).prod(axis=1)
    areas_b = (b[:, 2:] - b[:, :2]).prod(axis=1)
    return intersection / np.maximum(areas_a[:, None] + areas_b - intersection, 1e-12)


def compare_image(ref, predicted, categories, iou_threshold):
    """Pair detections by category and maximum total IoU, then report errors."""
    rbox = np.asarray(ref['bboxes']).reshape(-1, 4)
    rprob = np.asarray(ref['scores'])
    rcat = categories[np.asarray(ref['labels'], dtype=np.int64)]
    pbox = np.array([p['bbox'] for p in predicted], dtype=np.float32).reshape(-1, 4)
    pbox[:, 2:] += pbox[:, :2]
    pprob = np.array([p['score'] for p in predicted])
    pcat = np.array([p['category_id'] for p in predicted])
    ious, box_errors, score_errors = [], [], []
    for cat in np.intersect1d(rcat, pcat):
        ri, pi = np.flatnonzero(rcat == cat), np.flatnonzero(pcat == cat)
        overlap = _overlap(rbox[ri], pbox[pi])
        # Prioritize valid pairs, then maximize IoU among those matchings.
        valid = overlap >= iou_threshold
        cost = overlap + valid * (1 + min(len(ri), len(pi)))
        r, p = linear_sum_assignment(-cost)
        keep = valid[r, p]
        ious.extend(overlap[r[keep], p[keep]])
        left, right = ri[r[keep]], pi[p[keep]]
        box_errors.extend(np.abs(rbox[left] - pbox[right]).max(axis=1))
        score_errors.extend(np.abs(rprob[left] - pprob[right]))
    return dict(reference=len(rbox), jittor=len(pbox), matched=len(ious),
                min_iou=float(min(ious)) if ious else None,
                max_box_error_px=float(max(box_errors)) if ious else None,
                max_score_error=float(max(score_errors)) if ious else None)


def read_predictions(run, limit):
    """Read committed images during evaluation or use a completed JSON export."""
    database = run / 'progress.sqlite3'
    if database.is_file():
        with closing(sqlite3.connect(database.resolve().as_uri() + '?mode=ro', uri=True)) as db:
            rows = db.execute('SELECT image_id, payload FROM images ORDER BY idx LIMIT ?', (limit,))
            return {image_id: json.loads(payload) for image_id, payload in rows}
    ids = json.loads((run / 'image_ids.json').read_text())[:limit]
    predicted = {i: [] for i in ids}
    for row in json.loads((run / 'detections.json').read_text()):
        if row['image_id'] in predicted:
            predicted[row['image_id']].append(row)
    return predicted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path, help='Jittor run with saved predictions')
    parser.add_argument('reference', type=Path, help='Trusted PyTorch predictions.pkl')
    parser.add_argument('annotation', type=Path, help='COCO instances_val2017.json')
    parser.add_argument('--iou', type=float, default=0.5)
    parser.add_argument('--limit', type=int, default=1)
    args = parser.parse_args()
    if args.limit < 1 or not 0 < args.iou <= 1:
        parser.error('limit must be positive and IoU must be in (0, 1]')
    predicted = read_predictions(args.run, args.limit)
    if not predicted:
        parser.error('No committed images in this run')
    with args.reference.open('rb') as handle:
        refs = {row['img_id']: row['pred_instances'] for row in pickle.load(handle)
                if row['img_id'] in predicted}
    categories = np.array([cat['id'] for cat in json.loads(args.annotation.read_text())['categories']])
    report = {i: compare_image(refs[i], rows, categories, args.iou) for i, rows in predicted.items()}
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
