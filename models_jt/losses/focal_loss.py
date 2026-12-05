import jittor as jt
from jittor import nn


def _binary_cross_entropy_with_logits(logits: jt.Var, target: jt.Var) -> jt.Var:
    shift = (-logits).maximum(0)
    return (1 - target) * logits + shift + (
        (-shift).exp() + (-logits - shift).exp()).log()


def sigmoid_focal_loss(pred: jt.Var,
                       hot_target: jt.Var,
                       gamma: float = 2.0,
                       alpha: float = 0.25,
                       loss_weight: float = 1.0,
                       avg_factor: float = 1.0) -> jt.Var:
    """Compute sigmoid focal loss against dense binary/multi-hot targets."""
    prob = pred.sigmoid()
    pt = hot_target * prob + (1.0 - hot_target) * (1.0 - prob)
    focal_weight = (alpha * hot_target + (1.0 - alpha) * (1.0 - hot_target)) * (
        (1.0 - pt) ** gamma)
    loss = _binary_cross_entropy_with_logits(pred, hot_target) * focal_weight
    return loss_weight * loss.sum() / max(float(avg_factor), 1.0)


class FocalLoss(nn.Module):
    """Sigmoid Focal Loss for dense object detection."""

    def __init__(self,
                 use_sigmoid: bool = True,
                 gamma: float = 2.0,
                 alpha: float = 0.25,
                 loss_weight: float = 1.0,
                 **kwargs) -> None:
        super().__init__()
        if not use_sigmoid:
            raise NotImplementedError('Jittor FocalLoss currently supports use_sigmoid=True.')
        self.gamma = float(gamma)
        self.alpha = float(alpha)
        self.loss_weight = float(loss_weight)

    def execute(self,
                pred: jt.Var,
                target: jt.Var,
                avg_factor: float = 1.0) -> jt.Var:
        """Compute sigmoid focal loss.

        Args:
            pred (jt.Var): Logits of shape ``(N, C)``.
            target (jt.Var): Integer class labels of shape ``(N,)`` where
                ``C`` denotes background, or dense float targets of shape ``(N, C)``.
            avg_factor (float): Normalization denominator.
        """
        if target.ndim == pred.ndim and target.shape == pred.shape:
            hot = target.float32()
        else:
            num_classes = pred.shape[1]
            hot = (target[:, None] == jt.arange(num_classes)).float32()
        return sigmoid_focal_loss(
            pred,
            hot,
            gamma=self.gamma,
            alpha=self.alpha,
            loss_weight=self.loss_weight,
            avg_factor=avg_factor)
