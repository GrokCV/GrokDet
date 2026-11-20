import numpy as np
import jittor as jt
from mmengine.structures import InstanceData


def classwise_nms(boxes, scores, labels, threshold, limit):
    """Suppress overlapping xyxy boxes in score order, up to the output cap."""
    areas = np.prod(boxes[:, 2:] - boxes[:, :2], axis=1)
    order = np.argsort(-scores, kind='stable')
    keep = []
    while len(order) and len(keep) < limit:
        best, rest = order[0], order[1:]
        keep.append(best)
        same = labels[rest] == labels[best]
        peers = rest[same]
        wh = (np.minimum(boxes[best, 2:], boxes[peers, 2:])
              - np.maximum(boxes[best, :2], boxes[peers, :2]))
        overlap = np.prod(np.maximum(wh, 0), axis=1)
        suppress = same.copy()
        suppress[same] = overlap > threshold * (areas[best] + areas[peers] - overlap)
        order = rest[~suppress]
    return np.asarray(keep, dtype=np.intp)


def predict(levels, samples, strides, cfg):
    for i, sample in enumerate(samples):
        boxes, scores, labels = [], [], []
        for (cls, reg, center), stride in zip(levels, strides):
            height, width = cls.shape[2:]
            prob = cls[i].sigmoid().reshape(-1)
            candidates = jt.where(prob > cfg['score_thr'])[0]
            if not candidates.numel():
                continue
            values = prob[candidates]
            limit = cfg['nms_pre']
            if 0 < limit < candidates.numel():
                values, order = jt.topk(values, limit)
                candidates = candidates[order]
            point = candidates % (height * width)
            label = candidates // (height * width)
            x = (point % width) * stride + stride // 2
            y = (point // width) * stride + stride // 2
            distances = reg[i].reshape(4, -1)[:, point]
            boxes.append(jt.stack([x-distances[0], y-distances[1],
                                   x+distances[2], y+distances[3]], dim=1))
            scores.append(values * center[i].reshape(-1)[point].sigmoid())
            labels.append(label)
        if boxes:
            b = jt.concat(boxes).numpy()
            s = jt.concat(scores).numpy()
            c = jt.concat(labels).numpy().astype(np.int64)
        else:
            b = np.empty((0, 4), np.float32)
            s = np.empty(0, np.float32)
            c = np.empty(0, np.int64)
        h, w = sample.img_shape[:2]
        b = np.clip(b, 0, [w, h, w, h]).astype(np.float32)
        b /= np.tile(sample.scale_factor, 2)
        valid = ((b[:, 2:] - b[:, :2]) > cfg['min_bbox_size']).all(1)
        b, s, c = b[valid], s[valid], c[valid]
        keep = classwise_nms(b, s, c, cfg['nms']['iou_threshold'], cfg['max_per_img'])
        sample.pred_instances = InstanceData(bboxes=b[keep],
                                             scores=s[keep],
                                             labels=c[keep])
    return samples
