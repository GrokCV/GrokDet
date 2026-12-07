import jittor as jt
import numpy as np
from mmengine.structures import InstanceData

from ..ops import batched_nms


def predict(levels, samples, strides, cfg, norm_on_bbox: bool = False):
    """Decode FCOS multi-level outputs using native Jittor ``jt.nms``."""
    score_thr = float(cfg['score_thr'])
    nms_pre = int(cfg.get('nms_pre', 1000))
    min_bbox_size = float(cfg.get('min_bbox_size', 0))
    iou_thr = float(cfg['nms']['iou_threshold'])
    max_per_img = int(cfg.get('max_per_img', 100))

    for i, sample in enumerate(samples):
        boxes_list, scores_list, labels_list = [], [], []
        for (cls, reg, center), stride in zip(levels, strides):
            height, width = cls.shape[2:]
            prob = cls[i].sigmoid().reshape(-1)
            candidates = jt.where(prob > score_thr)[0]
            if not candidates.numel():
                continue
            values = prob[candidates]
            if 0 < nms_pre < candidates.numel():
                values, order = jt.topk(values, nms_pre)
                candidates = candidates[order]
            point = candidates % (height * width)
            label = candidates // (height * width)
            x = (point % width).float32() * stride + stride // 2
            y = (point // width).float32() * stride + stride // 2
            distances = reg[i].reshape(4, -1)[:, point]
            if norm_on_bbox:
                distances = distances * float(stride)
            boxes_list.append(
                jt.stack([
                    x - distances[0], y - distances[1],
                    x + distances[2], y + distances[3]
                ], dim=1))
            scores_list.append(values * center[i].reshape(-1)[point].sigmoid())
            labels_list.append(label)

        if boxes_list:
            b_var = jt.concat(boxes_list, dim=0)
            s_var = jt.concat(scores_list, dim=0)
            c_var = jt.concat(labels_list, dim=0)

            h, w = sample.img_shape[:2]
            b_var = jt.stack([
                b_var[:, 0].clamp(0.0, float(w)),
                b_var[:, 1].clamp(0.0, float(h)),
                b_var[:, 2].clamp(0.0, float(w)),
                b_var[:, 3].clamp(0.0, float(h)),
            ], dim=1)

            sf = np.asarray(sample.scale_factor, dtype=np.float32).reshape(-1)
            sf4 = np.tile(sf, 2) if sf.size == 2 else sf[:4]
            b_var = b_var / jt.array(sf4)[None, :]

            if min_bbox_size >= 0:
                valid = ((b_var[:, 2] - b_var[:, 0]) > min_bbox_size) & (
                    (b_var[:, 3] - b_var[:, 1]) > min_bbox_size)
                valid_idx = jt.where(valid)[0]
                b_var = b_var[valid_idx]
                s_var = s_var[valid_idx]
                c_var = c_var[valid_idx]

            keep = batched_nms(b_var, s_var, c_var, iou_thr, max_num=max_per_img)
            b = b_var[keep].float32().stop_grad()
            s = s_var[keep].float32().stop_grad()
            c = c_var[keep].int64().stop_grad()
        else:
            b = jt.zeros((0, 4), dtype='float32').stop_grad()
            s = jt.zeros((0,), dtype='float32').stop_grad()
            c = jt.zeros((0,), dtype='int64').stop_grad()

        sample.pred_instances = InstanceData(bboxes=b, scores=s, labels=c)
    return samples
