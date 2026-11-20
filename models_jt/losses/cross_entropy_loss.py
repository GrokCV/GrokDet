import jittor as jt
from jittor import nn

from .focal_loss import _binary_cross_entropy_with_logits


class CrossEntropyLoss(nn.Module):
    """Binary (sigmoid) or multi-class CrossEntropyLoss."""

    def __init__(self,
                 use_sigmoid: bool = False,
                 loss_weight: float = 1.0,
                 **kwargs) -> None:
        super().__init__()
        self.use_sigmoid = bool(use_sigmoid)
        self.loss_weight = float(loss_weight)

    def execute(self,
                pred: jt.Var,
                target: jt.Var,
                avg_factor: float = None) -> jt.Var:
        if self.use_sigmoid:
            loss = _binary_cross_entropy_with_logits(pred.reshape(-1), target.reshape(-1))
        else:
            loss = nn.cross_entropy_loss(pred, target, reduction='none')
        if avg_factor is not None:
            return self.loss_weight * loss.sum() / max(float(avg_factor), 1.0)
        return self.loss_weight * loss.mean()
