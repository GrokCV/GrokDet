"""Grounding DINO contrastive head matching ``models/dense_heads/grounding_dino_head.py``."""

import jittor as jt
from jittor import nn

from ..layers.transformer.dino_layers import RegressionHead


class ContrastiveEmbed(nn.Module):
    """Dot-product vision-text similarity with learnable temperature."""

    def __init__(self, log_scale: float = 0.0):
        super().__init__()
        self.log_scale = jt.full((1,), float(log_scale))

    def execute(self, features: jt.Var, text: jt.Var) -> jt.Var:
        return jt.matmul(features, text.permute(0, 2, 1)) * self.log_scale.exp()


class GroundingDINOHead(nn.Module):
    """Contrastive token-grounding and box-refinement branches for Grounding DINO."""

    def __init__(self,
                 num_classes: int = 80,
                 embed_dims: int = 256,
                 num_pred_layer: int = 7,
                 contrastive_cfg=None,
                 **kwargs) -> None:
        super().__init__()
        contrastive_cfg = contrastive_cfg or {}
        self.num_classes = int(num_classes)
        self.embed_dims = int(embed_dims)
        self.num_pred_layer = int(num_pred_layer)
        self.max_text_len = int(contrastive_cfg.get('max_text_len', 256))
        log_scale = float(contrastive_cfg.get('log_scale', 0.0))
        self.cls_branches = nn.ModuleList([
            ContrastiveEmbed(log_scale=log_scale)
            for _ in range(self.num_pred_layer)
        ])
        self.reg_branches = nn.ModuleList([
            RegressionHead(self.embed_dims)
            for _ in range(self.num_pred_layer)
        ])

    def init_weights(self) -> None:
        for reg in self.reg_branches:
            jt.init.constant_(reg[-1].weight, 0.0)
            jt.init.constant_(reg[-1].bias, 0.0)
