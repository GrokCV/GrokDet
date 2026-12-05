"""DINO detection head in native Jittor matching ``models/dense_heads/dino_head.py``."""

import jittor as jt
from jittor import nn

from ..layers.transformer.dino_layers import RegressionHead


class DINOHead(nn.Module):
    """Classification and iterative box-refinement branches for DINO."""

    def __init__(self,
                 num_classes: int = 80,
                 embed_dims: int = 256,
                 num_pred_layer: int = 7,
                 **kwargs) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.embed_dims = int(embed_dims)
        self.num_pred_layer = int(num_pred_layer)
        self.cls_branches = nn.ModuleList([
            nn.Linear(self.embed_dims, self.num_classes)
            for _ in range(self.num_pred_layer)
        ])
        self.reg_branches = nn.ModuleList([
            RegressionHead(self.embed_dims)
            for _ in range(self.num_pred_layer)
        ])

    def init_weights(self) -> None:
        # Bias corresponding to sigmoid prior probability 0.01.
        for classifier in self.cls_branches:
            jt.init.constant_(classifier.bias, -4.59511985013459)
        for reg in self.reg_branches:
            jt.init.constant_(reg[-1].weight, 0.0)
            jt.init.constant_(reg[-1].bias, 0.0)
