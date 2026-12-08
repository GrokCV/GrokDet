"""Batch-hard triplet loss, matching the PyTorch ReID objective."""
import jittor as jt
from jittor import nn


class TripletLoss(nn.Module):

    def __init__(self, margin=0.3, loss_weight=1.0, hard_mining=True):
        super().__init__()
        if not hard_mining:
            raise NotImplementedError('TripletLoss requires hard_mining=True')
        self.margin = float(margin)
        self.loss_weight = float(loss_weight)

    def execute(self, inputs, targets):
        targets = targets.reshape(-1)
        same = targets[:, None] == targets[None, :]
        if not bool((same == 0).any(dim=1).all().item()):
            raise ValueError(
                'TripletLoss requires at least two identities per batch')
        squared = (inputs * inputs).sum(1, keepdims=True)
        distances = (
            squared + squared.transpose(0, 1) -
            2 * inputs @ inputs.transpose(0, 1)).maximum(1e-12).sqrt()
        positive = jt.where(same, distances, -1e30).max(1)
        negative = jt.where(same, 1e30, distances).min(1)
        return self.loss_weight * (positive - negative +
                                   self.margin).maximum(0).mean()
