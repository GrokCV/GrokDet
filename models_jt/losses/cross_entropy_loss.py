import jittor as jt
from jittor import nn


class CrossEntropyLoss(nn.Module):
    """Binary (sigmoid) or multi-class CrossEntropyLoss using native ``jittor.nn``."""

    def __init__(self,
                 use_sigmoid: bool = False,
                 use_mask: bool = False,
                 reduction: str = 'mean',
                 loss_weight: float = 1.0,
                 ignore_index: int = -100,
                 avg_non_ignore: bool = False,
                 **kwargs) -> None:
        super().__init__()
        self.use_sigmoid = bool(use_sigmoid)
        self.use_mask = bool(use_mask)
        self.reduction = reduction
        self.loss_weight = float(loss_weight)
        self.ignore_index = int(ignore_index) if ignore_index is not None else -100
        self.avg_non_ignore = bool(avg_non_ignore)

    def execute(self,
                pred: jt.Var,
                target: jt.Var,
                weight: jt.Var = None,
                avg_factor: float = None,
                reduction_override: str = None,
                ignore_index: int = None) -> jt.Var:
        reduction = reduction_override or self.reduction
        if self.use_sigmoid or self.use_mask:
            pred_flat = pred.reshape(-1)
            target_flat = target.reshape(-1).float32()
            weight_flat = weight.reshape(-1).float32() if weight is not None else None
            if avg_factor is not None:
                loss_sum = nn.binary_cross_entropy_with_logits(
                    pred_flat, target_flat, weight=weight_flat, size_average=False)
                return self.loss_weight * loss_sum / max(float(avg_factor), 1.0)
            if reduction == 'sum':
                loss_sum = nn.binary_cross_entropy_with_logits(
                    pred_flat, target_flat, weight=weight_flat, size_average=False)
                return self.loss_weight * loss_sum
            loss_mean = nn.binary_cross_entropy_with_logits(
                pred_flat, target_flat, weight=weight_flat, size_average=True)
            return self.loss_weight * loss_mean

        eff_ignore = self.ignore_index if ignore_index is None else int(ignore_index)
        if eff_ignore >= 0:
            valid = (target != eff_ignore).float32()
            safe_target = jt.where(target != eff_ignore, target, 0)
            loss = nn.cross_entropy_loss(pred, safe_target, reduction='none') * valid
            if weight is not None:
                loss = loss * weight
            if avg_factor is not None:
                return self.loss_weight * loss.sum() / max(float(avg_factor), 1.0)
            if reduction == 'none':
                return self.loss_weight * loss
            if reduction == 'sum':
                return self.loss_weight * loss.sum()
            if self.avg_non_ignore:
                return self.loss_weight * loss.sum() / valid.sum().maximum(1.0)
            return self.loss_weight * loss.mean()

        loss = nn.cross_entropy_loss(pred, target, reduction='none')
        if weight is not None:
            loss = loss * weight
        if avg_factor is not None:
            return self.loss_weight * loss.sum() / max(float(avg_factor), 1.0)
        if reduction == 'none':
            return self.loss_weight * loss
        if reduction == 'sum':
            return self.loss_weight * loss.sum()
        return self.loss_weight * loss.mean()
