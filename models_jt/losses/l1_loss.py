"""L1 and SmoothL1 losses backed by native ``jittor.nn`` loss ops."""

import jittor as jt
from jittor import nn


class L1Loss(nn.Module):
    """L1 loss matching ``models/losses/smooth_l1_loss.py:L1Loss``."""

    def __init__(self,
                 reduction: str = 'mean',
                 loss_weight: float = 1.0,
                 **kwargs) -> None:
        super().__init__()
        self.reduction = reduction
        self.loss_weight = float(loss_weight)

    def execute(self,
                pred: jt.Var,
                target: jt.Var,
                weight: jt.Var = None,
                avg_factor: float = None,
                reduction_override: str = None) -> jt.Var:
        reduction = reduction_override or self.reduction
        if weight is None and avg_factor is None and reduction == 'mean':
            return self.loss_weight * nn.l1_loss(pred, target)
        loss = (pred - target).abs()
        if weight is not None:
            loss = loss * weight
        if avg_factor is not None:
            return self.loss_weight * loss.sum() / max(float(avg_factor), 1.0)
        if reduction == 'none':
            return self.loss_weight * loss
        if reduction == 'sum':
            return self.loss_weight * loss.sum()
        return self.loss_weight * loss.mean()


class SmoothL1Loss(nn.Module):
    """Smooth L1 loss backed by native ``jittor.nn.smooth_l1_loss``."""

    def __init__(self,
                 beta: float = 1.0,
                 reduction: str = 'mean',
                 loss_weight: float = 1.0,
                 **kwargs) -> None:
        super().__init__()
        self.beta = float(beta)
        self.reduction = reduction
        self.loss_weight = float(loss_weight)

    def execute(self,
                pred: jt.Var,
                target: jt.Var,
                weight: jt.Var = None,
                avg_factor: float = None,
                reduction_override: str = None) -> jt.Var:
        reduction = reduction_override or self.reduction
        if self.beta <= 0.0:
            loss = (pred - target).abs()
        elif self.beta == 1.0:
            loss = nn.smooth_l1_loss(target, pred, reduction='none')
        else:
            # beta * smooth_l1(target/beta, pred/beta) == SmoothL1_beta(pred, target)
            inv_beta = 1.0 / self.beta
            loss = self.beta * nn.smooth_l1_loss(
                target * inv_beta, pred * inv_beta, reduction='none')
        if weight is not None:
            loss = loss * weight
        if avg_factor is not None:
            return self.loss_weight * loss.sum() / max(float(avg_factor), 1.0)
        if reduction == 'none':
            return self.loss_weight * loss
        if reduction == 'sum':
            return self.loss_weight * loss.sum()
        return self.loss_weight * loss.mean()
