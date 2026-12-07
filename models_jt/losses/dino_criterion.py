"""Training targets and decoder supervision shared by DINO and Grounding DINO."""

from dataclasses import dataclass

import jittor as jt
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import expit

from ..layers.transformer.dino_layers import coordinate_encoding, inverse_sigmoid
from ..ops.boxes import as_numpy, bbox_cxcywh_to_xyxy, bbox_xyxy_to_cxcywh
from .focal_loss import sigmoid_focal_loss
from .iou_loss import GIoULoss


@dataclass
class Targets:
    labels: np.ndarray
    boxes: np.ndarray
    scale: np.ndarray
    positive_map: np.ndarray

    @classmethod
    def from_sample(cls, sample, token_to_class=None):
        h, w = sample.img_shape[:2]
        scale = np.array([w, h, w, h], dtype=np.float32)
        gt = sample.gt_instances
        labels = as_numpy(gt.labels).astype(np.int32).reshape(-1)
        boxes = as_numpy(gt.bboxes).astype(np.float32).reshape(-1, 4) / scale
        positive_map = (
            None if token_to_class is None else (token_to_class.T[labels] > 0).astype(np.float32)
        )
        return cls(labels, bbox_xyxy_to_cxcywh(boxes), scale, positive_map)


def _pairwise_giou(boxes: np.ndarray, gt: np.ndarray, scale: np.ndarray) -> np.ndarray:
    a = (bbox_cxcywh_to_xyxy(boxes) * scale)[:, None]
    b = (bbox_cxcywh_to_xyxy(gt) * scale)[None]
    inter = (np.minimum(a[..., 2:], b[..., 2:]) - np.maximum(a[..., :2], b[..., :2])).clip(0).prod(-1)
    union = (a[..., 2:] - a[..., :2]).prod(-1) + (b[..., 2:] - b[..., :2]).prod(-1) - inter
    enclosing = (np.maximum(a[..., 2:], b[..., 2:]) - np.minimum(a[..., :2], b[..., :2])).prod(-1)
    return inter / np.maximum(union, 1e-6) - (enclosing - union) / np.maximum(enclosing, 1e-6)


class DinoCriterion:
    """Hungarian matching, focal/L1/GIoU losses, and CDN query targets."""

    def __init__(self, head_cfg, train_cfg, dn_cfg):
        focal = head_cfg.get('loss_cls', {}) if isinstance(head_cfg, dict) else {}
        self.alpha = float(focal.get('alpha', 0.25))
        self.gamma = float(focal.get('gamma', 2.0))
        self.cls_weight = float(focal.get('loss_weight', 1.0))
        self.l1_weight = float(head_cfg.get('loss_bbox', {}).get('loss_weight', 5.0))
        self.giou = GIoULoss(loss_weight=float(head_cfg.get('loss_iou', {}).get('loss_weight', 2.0)))
        costs = {
            cost['type']: cost
            for cost in (train_cfg or {}).get('assigner', {}).get('match_costs', [])
        }
        cls_cost = costs.get('BinaryFocalLossCost', costs.get('FocalLossCost', {}))
        self.cost_alpha = float(cls_cost.get('alpha', 0.25))
        self.cost_gamma = float(cls_cost.get('gamma', 2.0))
        self.cost_cls = float(cls_cost.get('weight', 2.0))
        self.cost_l1 = float(costs.get('BBoxL1Cost', {}).get('weight', 5.0))
        self.cost_giou = float(costs.get('IoUCost', {}).get('weight', 2.0))
        self.dn = dn_cfg or {}

    def match(self, logits: jt.Var, boxes: jt.Var, target: Targets):
        if not len(target.labels):
            empty = np.empty(0, dtype=np.int32)
            return empty, empty
        # Assignment is discrete; only matched indices cross back into the graph.
        p = expit(logits.numpy())
        pos = -self.cost_alpha * (1 - p) ** self.cost_gamma * np.log(p + 1e-12)
        neg = -(1 - self.cost_alpha) * p ** self.cost_gamma * np.log(1 - p + 1e-12)
        if target.positive_map is None:
            cls = (pos - neg)[:, target.labels]
        else:
            cls = pos @ target.positive_map.T + neg @ (1 - target.positive_map).T
        predicted = boxes.numpy()
        l1 = np.abs(predicted[:, None] - target.boxes[None]).sum(-1)
        giou = _pairwise_giou(predicted, target.boxes, target.scale)
        rows, cols = linear_sum_assignment(self.cost_cls * cls + self.cost_l1 * l1 - self.cost_giou * giou)
        return rows.astype(np.int32), cols.astype(np.int32)

    def losses(self, logits: jt.Var, boxes: jt.Var, target: Targets, assignment, normalizer: float):
        rows, cols = assignment
        labels = np.zeros(tuple(logits.shape), dtype=np.float32)
        if target.positive_map is None:
            labels[rows, target.labels[cols]] = 1.0
        else:
            labels[rows] = target.positive_map[cols]
        hot = jt.array(labels).stop_grad()
        cls = sigmoid_focal_loss(
            logits, hot, gamma=self.gamma, alpha=self.alpha,
            loss_weight=self.cls_weight, avg_factor=normalizer)
        if len(rows):
            pred = boxes[jt.array(rows).stop_grad()]
            gt = jt.array(target.boxes[cols]).stop_grad()
            l1 = (pred - gt).abs().sum() * self.l1_weight / normalizer
            scale = jt.array(target.scale).stop_grad()
            giou = self.giou(
                bbox_cxcywh_to_xyxy(pred) * scale,
                bbox_cxcywh_to_xyxy(gt) * scale,
                avg_factor=normalizer)
        else:
            giou = l1 = boxes.sum() * 0.0
        return {'loss_cls': cls, 'loss_bbox': l1, 'loss_iou': giou}

    def batch_groups(self, samples):
        counts = [len(sample.gt_instances.labels) for sample in samples]
        largest = max(counts) if counts else 0
        cfg = self.dn.get('group_cfg', {})
        if cfg.get('dynamic', True):
            groups = max(1, cfg.get('num_dn_queries', 100) // largest) if largest else 1
        else:
            groups = max(1, int(cfg['num_groups']))
        return largest, groups, sum(counts)

    def denoising(self, target: Targets, embedding, largest: int, groups: int, num_queries: int):
        count = len(target.labels)
        slots = largest * groups * 2
        group_start = np.arange(groups, dtype=np.int32)[:, None] * (2 * largest)
        pos = (group_start + np.arange(count, dtype=np.int32)).reshape(-1)
        assignment = pos, np.tile(np.arange(count, dtype=np.int32), groups)
        if not slots:
            return None, None, None, assignment
        classes = np.zeros(slots, dtype=np.int32)
        occupied = np.zeros((slots, 1), dtype=np.float32)
        references = np.full((slots, 4), 0.5, dtype=np.float32)
        if count:
            active = np.concatenate((pos, pos + largest))
            gt_ids = np.tile(assignment[1], 2)
            labels = target.labels[gt_ids].copy()
            corrupt = np.random.rand(len(labels)) < self.dn.get('label_noise_scale', 0.5) * 0.5
            labels[corrupt] = np.random.randint(embedding.weight.shape[0], size=corrupt.sum())
            classes[active], occupied[active] = labels, 1.0
            boxes = target.boxes[gt_ids]
            magnitude = np.random.rand(*boxes.shape)
            magnitude[len(pos):] += 1.0
            sign = np.random.randint(2, size=boxes.shape) * 2 - 1
            noise = magnitude * sign * np.tile(boxes[:, 2:], (1, 2)) * (0.5 * self.dn.get('box_noise_scale', 1.0))
            noisy = bbox_xyxy_to_cxcywh(np.clip(bbox_cxcywh_to_xyxy(boxes) + noise, 0.0, 1.0)).clip(0.0, 1.0)
            # Match reference inverse_sigmoid(eps=1e-3) followed by sigmoid.
            a, b = np.maximum(noisy, 1e-3), np.maximum(1.0 - noisy, 1e-3)
            references[active] = a / (a + b)
        mask = np.zeros((slots + num_queries, slots + num_queries), dtype=bool)
        group_ids = np.arange(slots) // (2 * largest)
        mask[:slots, :slots] = group_ids[:, None] != group_ids[None, :]
        mask[slots:, :slots] = True
        query = embedding(jt.array(classes).stop_grad()) * jt.array(occupied).stop_grad()
        return query.unsqueeze(0), jt.array(references[None]).stop_grad(), jt.array(mask[None]).stop_grad(), assignment


def decoder_losses(model, memory: jt.Var, shapes, logits: jt.Var, box_logits: jt.Var,
                   target: Targets, batch, text=None, criterion=None,
                   valid_ratios=None, memory_mask=None):
    criterion = criterion or model.bbox_head.criterion
    largest, groups, _ = batch
    count = min(model.query_embedding.weight.shape[0], logits.shape[1])
    _, indices = jt.topk(logits.max(dim=-1), count, dim=1)
    enc_logits = logits[0, indices[0]]
    enc_boxes = box_logits[0, indices[0]].sigmoid()
    reference = enc_boxes.detach().unsqueeze(0)
    query = model.query_embedding.weight[:count].unsqueeze(0)
    enc_match = criterion.match(enc_logits, enc_boxes, target)
    enc_losses = criterion.losses(enc_logits, enc_boxes, target, enc_match, 1.0)
    losses = {'enc_' + k: v for k, v in enc_losses.items()}

    dn_query, dn_reference, mask, dn_assignment = criterion.denoising(
        target, model.dn_query_generator.label_embedding, largest, groups, count)
    slots = 2 * groups * largest
    if slots:
        query = jt.concat((dn_query, query), 1)
        reference = jt.concat((dn_reference, reference), 1)
    else:
        query = query + model.dn_query_generator.label_embedding.weight[0, 0] * 0.0

    num_feats = model.embed_dims // 2
    ratios_4d = (
        jt.concat((valid_ratios, valid_ratios), dim=-1)[:, None, :, :]
        if valid_ratios is not None else None
    )
    for i, layer in enumerate(model.decoder.layers):
        geometry = reference.detach()
        pos = model.decoder.ref_point_head(coordinate_encoding(geometry, num_feats=num_feats))
        if text is None:
            refs = geometry.unsqueeze(2) * ratios_4d if ratios_4d is not None else geometry.unsqueeze(2)
            query = layer(query, pos, memory, shapes, refs, mask=mask, memory_mask=memory_mask)
        else:
            query = layer(
                query, pos, memory, shapes, geometry, text, mask=mask,
                valid_ratios=valid_ratios, memory_mask=memory_mask)
        hidden = model.decoder.norm(query)
        classifier = model.bbox_head.cls_branches[i]
        cls = (classifier(hidden) if text is None else classifier(hidden, text))[0]
        reg = model.bbox_head.reg_branches[i]
        boxes = (reg(hidden) + inverse_sigmoid(reference)).sigmoid()[0]
        prefix = '' if i == len(model.decoder.layers) - 1 else f'd{i}.'
        assigned = criterion.match(cls[slots:], boxes[slots:], target)
        matched = criterion.losses(cls[slots:], boxes[slots:], target, assigned, 1.0)
        losses.update({prefix + k: v for k, v in matched.items()})
        if slots:
            dn = criterion.losses(cls[:slots], boxes[:slots], target, dn_assignment, 1.0)
        else:
            dn = {k: v * 0.0 for k, v in matched.items()}
        losses.update({prefix + 'dn_' + k: v for k, v in dn.items()})
        if i + 1 < len(model.decoder.layers):
            reference = (reg(query) + inverse_sigmoid(geometry, eps=1e-3)).sigmoid()
    return losses, len(enc_match[0])


def batch_losses(image_results, batch):
    result, matches = {}, 0
    for image_losses, count in image_results:
        matches += count
        for name, loss in image_losses.items():
            result[name] = result[name] + loss if name in result else loss
    _, groups, total_gt = batch
    denominators = [matches, groups * total_gt]
    if jt.in_mpi and jt.world_size > 1:
        denominators = jt.array(denominators).float32().mpi_all_reduce('mean').numpy()
    match_norm, dn_norm = [max(1.0, float(n)) for n in denominators]
    return {
        name: loss / (dn_norm if 'dn_loss_' in name else match_norm)
        for name, loss in result.items()
    }
