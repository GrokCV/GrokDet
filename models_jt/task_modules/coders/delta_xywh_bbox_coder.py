"""Delta XYWH bounding box coder matching ``models/task_modules/coders``."""

from ...ops.boxes import decode_boxes, encode_boxes


class DeltaXYWHBBoxCoder:
    """Encode/decode bounding boxes relative to anchor/proposal priors."""

    def __init__(self,
                 target_means=(0.0, 0.0, 0.0, 0.0),
                 target_stds=(1.0, 1.0, 1.0, 1.0),
                 clip_border: bool = True,
                 **kwargs) -> None:
        self.means = list(target_means)
        self.stds = list(target_stds)
        self.clip_border = bool(clip_border)

    def encode(self, bboxes, gt_bboxes):
        return encode_boxes(bboxes, gt_bboxes, self.means, self.stds)

    def decode(self, bboxes, pred_bboxes, max_shape=None):
        return decode_boxes(bboxes, pred_bboxes, self.means, self.stds, max_shape)
