"""Max-IoU box assigner matching ``models/task_modules/assigners``."""

from dataclasses import dataclass
import numpy as np

from ...ops.boxes import assign_boxes


@dataclass
class AssignResult:
    num_gts: int
    gt_inds: np.ndarray


class MaxIoUAssigner:
    """Assign each prior/proposal to background (0), ignore (-1), or 1-based GT."""

    def __init__(self,
                 pos_iou_thr: float = 0.5,
                 neg_iou_thr=0.5,
                 min_pos_iou: float = 0.0,
                 match_low_quality: bool = True,
                 gt_max_assign_all: bool = True,
                 ignore_iof_thr: float = -1.0,
                 **kwargs) -> None:
        self.cfg = dict(
            type='MaxIoUAssigner',
            pos_iou_thr=pos_iou_thr,
            neg_iou_thr=neg_iou_thr,
            min_pos_iou=min_pos_iou,
            match_low_quality=match_low_quality,
            gt_max_assign_all=gt_max_assign_all,
            ignore_iof_thr=ignore_iof_thr)

    def assign(self, priors: np.ndarray, gt_bboxes: np.ndarray) -> AssignResult:
        assigned = assign_boxes(priors, gt_bboxes, self.cfg)
        return AssignResult(num_gts=len(gt_bboxes), gt_inds=assigned)
