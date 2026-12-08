import jittor as jt
from jittor import nn


class IoULoss(nn.Module):
    """IoU / GIoU loss for bounding box regression."""

    def __init__(self,
                 mode: str = 'iou',
                 eps: float = 1e-6,
                 loss_weight: float = 1.0,
                 reduction: str = 'mean',
                 **kwargs) -> None:
        super().__init__()
        if mode not in ('iou', 'giou', 'linear', 'square', 'log'):
            raise ValueError(f'Unsupported IoULoss mode: {mode!r}')
        self.mode = mode
        self.eps = float(eps)
        self.loss_weight = float(loss_weight)
        self.reduction = reduction

    def execute(self,
                pred: jt.Var,
                target: jt.Var,
                weight: jt.Var = None,
                avg_factor: float = None,
                ltrb: bool = False) -> jt.Var:
        """Compute IoU or GIoU loss.

        Args:
            pred (jt.Var): Shape ``(N, 4)``, either ``xyxy`` or ``ltrb`` distances.
            target (jt.Var): Shape ``(N, 4)`` matching ``pred`` format.
            weight (jt.Var, optional): Per-sample weights of shape ``(N,)``.
            avg_factor (float, optional): Normalization denominator.
            ltrb (bool): If True, inputs are ``(l, t, r, b)`` distances.
        """
        if ltrb:
            pred_area = (pred[:, 0] + pred[:, 2]) * (pred[:, 1] + pred[:, 3])
            target_area = (target[:, 0] + target[:, 2]) * (target[:, 1] + target[:, 3])
            w_inter = jt.minimum(pred[:, 0], target[:, 0]) + jt.minimum(pred[:, 2], target[:, 2])
            h_inter = jt.minimum(pred[:, 1], target[:, 1]) + jt.minimum(pred[:, 3], target[:, 3])
            inter = w_inter.maximum(0.0) * h_inter.maximum(0.0)
            union = (pred_area + target_area - inter).maximum(self.eps)
            iou = inter / union
            if self.mode == 'giou':
                w_enclose = jt.maximum(pred[:, 0], target[:, 0]) + jt.maximum(pred[:, 2], target[:, 2])
                h_enclose = jt.maximum(pred[:, 1], target[:, 1]) + jt.maximum(pred[:, 3], target[:, 3])
                enclose = (w_enclose * h_enclose).maximum(self.eps)
                giou = iou - (enclose - union) / enclose
                loss = 1.0 - giou
            else:
                loss = -iou.maximum(self.eps).log()
        else:
            x1 = jt.maximum(pred[:, 0], target[:, 0])
            y1 = jt.maximum(pred[:, 1], target[:, 1])
            x2 = jt.minimum(pred[:, 2], target[:, 2])
            y2 = jt.minimum(pred[:, 3], target[:, 3])
            inter = (x2 - x1).maximum(0.0) * (y2 - y1).maximum(0.0)
            pred_area = (pred[:, 2] - pred[:, 0]).maximum(0.0) * (pred[:, 3] - pred[:, 1]).maximum(0.0)
            target_area = (target[:, 2] - target[:, 0]).maximum(0.0) * (target[:, 3] - target[:, 1]).maximum(0.0)
            union = (pred_area + target_area - inter).maximum(self.eps)
            iou = inter / union
            if self.mode == 'giou':
                ex1 = jt.minimum(pred[:, 0], target[:, 0])
                ey1 = jt.minimum(pred[:, 1], target[:, 1])
                ex2 = jt.maximum(pred[:, 2], target[:, 2])
                ey2 = jt.maximum(pred[:, 3], target[:, 3])
                enclose = ((ex2 - ex1).maximum(0.0) * (ey2 - ey1).maximum(0.0)).maximum(self.eps)
                giou = iou - (enclose - union) / enclose
                loss = 1.0 - giou
            else:
                loss = -iou.maximum(self.eps).log()

        if self.mode == 'linear':
            loss = 1 - iou
        elif self.mode == 'square':
            loss = 1 - iou ** 2
        if weight is not None:
            loss = loss * weight
        if avg_factor is not None:
            denom = avg_factor.maximum(self.eps) if isinstance(avg_factor, jt.Var) else max(float(avg_factor), self.eps)
            return self.loss_weight * loss.sum() / denom
        if self.reduction == 'none':
            return self.loss_weight * loss
        return self.loss_weight * (loss.sum() if self.reduction == 'sum' else loss.mean())


class GIoULoss(IoULoss):
    """Generalized IoU loss (alias matching MMDet/GrokDet configs)."""

    def __init__(self, eps: float = 1e-6, loss_weight: float = 1.0, **kwargs) -> None:
        super().__init__(mode='giou', eps=eps, loss_weight=loss_weight, **kwargs)
