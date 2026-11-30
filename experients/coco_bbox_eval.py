"""Evaluate COCO bbox predictions with one category's matching data in memory."""
import contextlib
import os
from array import array

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


def evaluate_bbox(coco, image_ids, image_predictions):
    """Return COCOeval.stats using MMDetection's maxDets=[100, 300, 1000].

    image_predictions yields an iterable of COCO bbox detection dictionaries
    per image, in detection order. Stable sorting in COCOeval uses that order
    to break equal-score ties.
    """
    ids = sorted(set(image_ids))
    selected = set(ids)
    categories = sorted(coco.getCatIds())
    by_class = {category: array('d') for category in categories}
    for rows in image_predictions:
        for row in rows:
            image_id = row['image_id']
            if image_id not in selected:
                raise ValueError(f'Prediction for an unevaluated image: {image_id}')
            by_class[row['category_id']].extend((image_id, *row['bbox'], row['score']))

    result = COCOeval(coco, iouType='bbox')
    result.params.imgIds = ids
    result.params.catIds = categories
    result.params.maxDets = [100, 300, 1000]
    p = result.params
    # Full precision/recall are small. evalImgs and the IoU matrices dominate
    # peak memory and can be discarded as soon as each category accumulates.
    precision = np.full((len(p.iouThrs), len(p.recThrs), len(categories),
                         len(p.areaRng), len(p.maxDets)), -1.)
    recall = np.full((len(p.iouThrs), len(categories), len(p.areaRng), len(p.maxDets)), -1.)
    with open(os.devnull, 'w') as sink, contextlib.redirect_stdout(sink):
        for idx, category in enumerate(categories):
            rows = np.frombuffer(by_class.pop(category), dtype=np.float64).reshape(-1, 6)
            if len(rows):
                det = coco.loadRes([dict(image_id=int(r[0]), category_id=category,
                                         bbox=r[1:5].tolist(), score=float(r[5])) for r in rows])
            else:
                det = COCO()
                det.dataset = dict(images=coco.dataset['images'], categories=coco.dataset['categories'],
                                   annotations=[])
                det.createIndex()
            evaluator = COCOeval(coco, det, 'bbox')
            evaluator.params.catIds = [category]
            evaluator.params.imgIds = ids
            evaluator.params.maxDets = p.maxDets
            evaluator.evaluate()
            evaluator.accumulate()
            precision[:, :, idx] = evaluator.eval['precision'][:, :, 0]
            recall[:, idx] = evaluator.eval['recall'][:, 0]
            del evaluator, det, rows
    result.eval = dict(precision=precision, recall=recall)
    result.summarize()
    return result.stats
