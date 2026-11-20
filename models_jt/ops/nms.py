"""Native Jittor NMS operators leveraging ``jt.nms`` (C++/CUDA)."""

import jittor as jt


def batched_nms(boxes: jt.Var,
                scores: jt.Var,
                labels: jt.Var,
                iou_threshold: float,
                max_num: int = -1) -> jt.Var:
    """Class-aware NMS accelerated by Jittor's native ``jt.nms``.

    Args:
        boxes (jt.Var): Shape ``(N, 4)`` in ``xyxy`` format.
        scores (jt.Var): Shape ``(N,)`` confidence scores.
        labels (jt.Var): Shape ``(N,)`` integer class indices.
        iou_threshold (float): IoU suppression threshold.
        max_num (int): Maximum boxes to keep; ``<= 0`` keeps all.

    Returns:
        jt.Var: 1D int32 indices of kept boxes sorted by descending score.
    """
    if boxes.numel() == 0:
        return jt.zeros((0,), dtype=jt.int32)

    max_coord = boxes.max()
    offsets = labels.float32() * (max_coord + 2.0)
    # Jittor's built-in jt.nms adds +1 to box width/height (VOC convention);
    # subtracting 1 from x2/y2 yields exact continuous xyxy IoU.
    boxes_for_nms = jt.stack([
        boxes[:, 0] + offsets,
        boxes[:, 1] + offsets,
        boxes[:, 2] + offsets - 1.0,
        boxes[:, 3] + offsets - 1.0,
    ], dim=1)
    dets = jt.concat([boxes_for_nms, scores[:, None]], dim=1)
    keep = jt.nms(dets, float(iou_threshold))
    if max_num > 0 and keep.shape[0] > max_num:
        keep = keep[:max_num]
    return keep
