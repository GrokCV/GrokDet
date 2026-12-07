"""DINO detection head in native Jittor matching ``models/dense_heads/dino_head.py``."""

import jittor as jt
from jittor import nn
from mmengine.structures import InstanceData

from ..layers.transformer.dino_layers import RegressionHead, top_detections
from ..losses.dino_criterion import (DinoCriterion, Targets, batch_losses,
                                     decoder_losses)


class DINOHead(nn.Module):
    """Classification, box-refinement, matching, and supervision for DINO."""

    def __init__(self,
                 num_classes: int = 80,
                 embed_dims: int = 256,
                 num_pred_layer: int = 7,
                 loss_cls=None,
                 loss_bbox=None,
                 loss_iou=None,
                 train_cfg=None,
                 dn_cfg=None,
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
        head_cfg = dict(
            loss_cls=loss_cls or {},
            loss_bbox=loss_bbox or {},
            loss_iou=loss_iou or {})
        self.criterion = DinoCriterion(head_cfg, train_cfg, dn_cfg)

    def init_weights(self) -> None:
        # Bias corresponding to sigmoid prior probability 0.01.
        for classifier in self.cls_branches:
            jt.init.constant_(classifier.bias, -4.59511985013459)
        for reg in self.reg_branches:
            jt.init.constant_(reg[-1].weight, 0.0)
            jt.init.constant_(reg[-1].bias, 0.0)

    def batch_groups(self, samples):
        return self.criterion.batch_groups(samples)

    def loss_single(self, model, memory, shapes, logits, box_logits,
                    target: Targets, batch, text=None, valid_ratios=None,
                    memory_mask=None):
        return decoder_losses(
            model, memory, shapes, logits, box_logits, target, batch,
            text=text, criterion=self.criterion, valid_ratios=valid_ratios,
            memory_mask=memory_mask)

    def reduce_batch_losses(self, image_results, batch):
        return batch_losses(image_results, batch)

    def predict_single(self, scores: jt.Var, boxes: jt.Var, sample, max_per_img: int) -> InstanceData:
        height, width = sample.img_shape[:2]
        xyxy, det_scores, labels = top_detections(
            scores, boxes, (height, width), sample.scale_factor, max_per_img)
        return InstanceData(
            bboxes=xyxy.float32().stop_grad(),
            scores=det_scores.float32().stop_grad(),
            labels=labels.int64().stop_grad())
