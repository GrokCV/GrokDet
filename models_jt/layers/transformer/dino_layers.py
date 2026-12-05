"""Transformer layers and helpers shared by DINO and Grounding DINO in Jittor."""

import math

import jittor as jt
from jittor import nn
import numpy as np

from ...ops.boxes import bbox_cxcywh_to_xyxy


def coordinate_encoding(coords: jt.Var, num_feats: int = 128, temperature: float = 10000.0) -> jt.Var:
    """Encode normalized ``xy`` or ``cxcywh`` coordinates with y embedded before x."""
    half = int(num_feats) // 2
    frequencies = float(temperature) ** (jt.arange(half).float32() / float(half))
    order = (1, 0) if coords.shape[-1] == 2 else (1, 0, 2, 3)
    parts = []
    for axis in order:
        phase = coords[..., axis:axis + 1] * (2.0 * math.pi) / frequencies
        parts.append(
            jt.stack((phase.sin(), phase.cos()), dim=-1)
            .reshape((*coords.shape[:-1], int(num_feats))))
    return jt.concat(parts, dim=-1)


def inverse_sigmoid(x: jt.Var, eps: float = 1e-5) -> jt.Var:
    x = x.clamp(0.0, 1.0)
    return (jt.maximum(x, eps) / jt.maximum(1.0 - x, eps)).log()


def prepare_pyramid(features, level_embed: jt.Var, num_feats: int = 128, temperature: float = 20.0):
    """Flatten multi-level features and build unpadded reference points and proposals."""
    values, positions, refs, proposals, shapes, valid_masks = [], [], [], [], [], []
    for level, feature in enumerate(features):
        batch, channels, height, width = feature.shape
        if batch != 1:
            raise ValueError('DINO feature pyramids are built for one unpadded image at a time')
        shapes.append((height, width))
        values.append(feature.reshape((batch, channels, -1)).transpose(0, 2, 1))
        y, x = jt.meshgrid(jt.arange(height).float32(), jt.arange(width).float32())
        xy = jt.stack((x, y), dim=-1).reshape((1, -1, 2))
        wh = jt.array([width, height]).float32()
        positions.append(
            coordinate_encoding((xy + 1.0) / (wh + 1e-6), num_feats=num_feats, temperature=temperature)
            + level_embed[level])
        ref = (xy + 0.5) / wh
        refs.append(ref.unsqueeze(2))
        size = jt.ones_like(ref) * (0.05 * (2 ** level))
        box = jt.concat((ref, size), dim=-1)
        # Derive valid mask in IEEE float32 so boundary rounding matches MMDetection across devices.
        center_x = (np.arange(width, dtype=np.float32) + np.float32(0.5)) / np.float32(width)
        center_y = (np.arange(height, dtype=np.float32) + np.float32(0.5)) / np.float32(height)
        valid_x = (center_x > np.float32(0.01)) & (center_x < np.float32(0.99))
        valid_y = (center_y > np.float32(0.01)) & (center_y < np.float32(0.99))
        valid = jt.array((valid_y[:, None] & valid_x[None, :]).reshape(1, -1, 1)).stop_grad()
        valid_masks.append(valid)
        proposals.append(jt.where(valid, (box / (1.0 - box)).log(), float('inf')))
    return (jt.concat(values, 1), jt.concat(positions, 1), shapes,
            jt.concat(refs, 1), jt.concat(proposals, 1), jt.concat(valid_masks, 1))


def select_proposals(logits: jt.Var, box_logits: jt.Var, count: int = 900) -> jt.Var:
    count = min(int(count), logits.shape[1])
    _, indices = jt.topk(logits.max(dim=-1), count, dim=1)
    return box_logits[:, indices[0], :].sigmoid()


def top_detections(scores: jt.Var, boxes: jt.Var, image_shape, scale_factor, count: int = 300):
    """Postprocess sigmoid class probabilities into original-image ``xyxy`` boxes."""
    height, width = image_shape[:2]
    probabilities = scores.reshape((-1,))
    best, flat = jt.topk(probabilities, min(int(count), probabilities.shape[0]))
    num_classes = scores.shape[-1]
    labels = flat % num_classes
    selected = boxes[0, flat // num_classes]
    corners = bbox_cxcywh_to_xyxy(selected)
    sx, sy = scale_factor[:2]
    scale = jt.array([width / sx, height / sy, width / sx, height / sy]).float32()
    return corners.clamp(0.0, 1.0) * scale, best, labels


class MultiScaleDeformableAttention(nn.Module):
    """Multi-scale deformable attention using half-pixel bilinear grid sampling."""

    def __init__(self, embed_dims: int = 256, num_heads: int = 8,
                 num_levels: int = 4, num_points: int = 4, **kwargs):
        super().__init__()
        self.embed_dims = int(embed_dims)
        self.num_heads = int(num_heads)
        self.num_levels = int(num_levels)
        self.num_points = int(num_points)
        self.head_dim = self.embed_dims // self.num_heads
        self.sampling_offsets = nn.Linear(
            self.embed_dims, self.num_heads * self.num_levels * self.num_points * 2)
        self.attention_weights = nn.Linear(
            self.embed_dims, self.num_heads * self.num_levels * self.num_points)
        self.value_proj = nn.Linear(self.embed_dims, self.embed_dims)
        self.output_proj = nn.Linear(self.embed_dims, self.embed_dims)

    def init_weights(self) -> None:
        for layer in (self.value_proj, self.output_proj):
            jt.init.xavier_uniform_(layer.weight)
            jt.init.constant_(layer.bias, 0.0)
        jt.init.constant_(self.sampling_offsets.weight, 0.0)
        jt.init.constant_(self.attention_weights.weight, 0.0)
        jt.init.constant_(self.attention_weights.bias, 0.0)
        theta = np.arange(self.num_heads) * (2.0 * np.pi / self.num_heads)
        directions = np.stack((np.cos(theta), np.sin(theta)), axis=1)
        directions /= np.abs(directions).max(axis=1, keepdims=True)
        grid = (directions[:, None, None, :]
                * np.ones((1, self.num_levels, 1, 1))
                * np.arange(1, self.num_points + 1)[None, None, :, None])
        self.sampling_offsets.bias.assign(jt.array(grid.astype(np.float32).reshape(-1)))

    def execute(self, query: jt.Var, value: jt.Var, shapes, references: jt.Var) -> jt.Var:
        batch, queries, _ = query.shape
        heads, levels, points, depth = self.num_heads, self.num_levels, self.num_points, self.head_dim
        values = self.value_proj(value).reshape((batch, -1, heads, depth))
        offsets = self.sampling_offsets(query).reshape((batch, queries, heads, levels, points, 2))
        weights = self.attention_weights(query).reshape((batch, queries, heads, -1))
        weights = nn.softmax(weights, dim=-1).reshape((batch, queries, heads, levels, points))
        centre = references[:, :, None, :, None, :2]
        if references.shape[-1] == 2:
            normalizer = jt.array([[w, h] for h, w in shapes]).float32()
            locations = centre + offsets / normalizer.reshape((1, 1, 1, levels, 1, 2))
        else:
            locations = centre + offsets * references[:, :, None, :, None, 2:] * (0.5 / points)
        grids = 2.0 * locations - 1.0
        start = 0
        total = None
        for level, (h, w) in enumerate(shapes):
            end = start + h * w
            feat = values[:, start:end].transpose(0, 2, 3, 1).reshape((batch * heads, depth, h, w))
            grid = grids[:, :, :, level].transpose(0, 2, 1, 3, 4)
            sampled = nn.grid_sample(
                feat, grid.reshape((batch * heads, queries, points, 2)),
                mode='bilinear', padding_mode='zeros', align_corners=False)
            sampled = sampled.reshape((batch, heads, depth, queries, points)).transpose(0, 3, 1, 2, 4)
            contribution = (sampled * weights[:, :, :, level, None, :]).sum(-1)
            total = contribution if total is None else total + contribution
            start = end
        return self.output_proj(total.reshape((batch, queries, self.embed_dims)))


DeformAttention = MultiScaleDeformableAttention


class PackedAttention(nn.Module):
    """Multi-head attention using packed Q/K/V weights matching ``nn.MultiheadAttention``."""

    def __init__(self, embed_dims: int = 256, num_heads: int = 8):
        super().__init__()
        self.embed_dims = int(embed_dims)
        self.heads = int(num_heads)
        self.in_proj_weight = jt.zeros((3 * self.embed_dims, self.embed_dims))
        self.in_proj_bias = jt.zeros((3 * self.embed_dims,))
        self.out_proj = nn.Linear(self.embed_dims, self.embed_dims)

    def execute(self, query: jt.Var, key: jt.Var, value: jt.Var, mask=None) -> jt.Var:
        batch, length, channels = query.shape
        head_dim = channels // self.heads
        projected = []
        for idx, x in enumerate((query, key, value)):
            rows = slice(idx * channels, (idx + 1) * channels)
            x = nn.linear(x, self.in_proj_weight[rows], self.in_proj_bias[rows])
            projected.append(x.reshape((batch, -1, self.heads, head_dim)).transpose(0, 2, 1, 3))
        q, k, v = projected
        logits = jt.matmul(q * (head_dim ** -0.5), k.transpose(0, 1, 3, 2))
        if mask is not None:
            logits = jt.where(mask.unsqueeze(1), float('-inf'), logits)
        context = jt.matmul(nn.softmax(logits, dim=-1), v)
        return self.out_proj(context.transpose(0, 2, 1, 3).reshape((batch, length, channels)))


class SelfAttention(nn.Module):
    def __init__(self, embed_dims: int = 256, num_heads: int = 8, **kwargs):
        super().__init__()
        self.attn = PackedAttention(embed_dims=embed_dims, num_heads=num_heads)

    def execute(self, query: jt.Var, key: jt.Var, value: jt.Var, mask=None) -> jt.Var:
        return self.attn(query, key, value, mask)


class FFN(nn.Module):
    def __init__(self, embed_dims: int = 256, feedforward_channels: int = 2048, **kwargs):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Sequential(nn.Linear(embed_dims, feedforward_channels), nn.ReLU()),
            nn.Linear(feedforward_channels, embed_dims))

    def execute(self, x: jt.Var) -> jt.Var:
        return x + self.layers(x)


class RefPointHead(nn.Module):
    def __init__(self, embed_dims: int = 256):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.Linear(2 * embed_dims, embed_dims),
            nn.Linear(embed_dims, embed_dims),
        ])

    def execute(self, encoding: jt.Var) -> jt.Var:
        return self.layers[1](nn.relu(self.layers[0](encoding)))


class RegressionHead(nn.Sequential):
    def __init__(self, embed_dims: int = 256):
        super().__init__(
            nn.Linear(embed_dims, embed_dims), nn.ReLU(),
            nn.Linear(embed_dims, embed_dims), nn.ReLU(),
            nn.Linear(embed_dims, 4))


class DeformableDetrTransformerEncoderLayer(nn.Module):
    def __init__(self, embed_dims: int = 256, num_heads: int = 8,
                 num_levels: int = 4, num_points: int = 4,
                 feedforward_channels: int = 2048, **kwargs):
        super().__init__()
        self.self_attn = MultiScaleDeformableAttention(
            embed_dims=embed_dims, num_heads=num_heads,
            num_levels=num_levels, num_points=num_points)
        self.ffn = FFN(embed_dims=embed_dims, feedforward_channels=feedforward_channels)
        self.norms = nn.ModuleList([nn.LayerNorm(embed_dims) for _ in range(2)])

    def execute(self, value: jt.Var, position: jt.Var, shapes, references: jt.Var) -> jt.Var:
        x = self.norms[0](value + self.self_attn(value + position, value, shapes, references))
        return self.norms[1](self.ffn(x))


EncoderLayer = DeformableDetrTransformerEncoderLayer


class DeformableDetrTransformerEncoder(nn.Module):
    def __init__(self, num_layers: int = 6, layer_cfg=None, **kwargs):
        super().__init__()
        layer_cfg = layer_cfg or {}
        attn_cfg = layer_cfg.get('self_attn_cfg', {})
        ffn_cfg = layer_cfg.get('ffn_cfg', {})
        self.embed_dims = int(attn_cfg.get('embed_dims', ffn_cfg.get('embed_dims', 256)))
        self.layers = nn.ModuleList([
            DeformableDetrTransformerEncoderLayer(
                embed_dims=self.embed_dims,
                num_heads=int(attn_cfg.get('num_heads', 8)),
                num_levels=int(attn_cfg.get('num_levels', 4)),
                num_points=int(attn_cfg.get('num_points', 4)),
                feedforward_channels=int(ffn_cfg.get('feedforward_channels', 2048)))
            for _ in range(int(num_layers))
        ])

    def execute(self, x: jt.Var, position: jt.Var, shapes, references: jt.Var) -> jt.Var:
        for layer in self.layers:
            x = layer(x, position, shapes, references)
        return x


class DinoTransformerDecoderLayer(nn.Module):
    def __init__(self, embed_dims: int = 256, num_heads: int = 8,
                 num_levels: int = 4, num_points: int = 4,
                 feedforward_channels: int = 2048, **kwargs):
        super().__init__()
        self.self_attn = SelfAttention(embed_dims=embed_dims, num_heads=num_heads)
        self.cross_attn = MultiScaleDeformableAttention(
            embed_dims=embed_dims, num_heads=num_heads,
            num_levels=num_levels, num_points=num_points)
        self.ffn = FFN(embed_dims=embed_dims, feedforward_channels=feedforward_channels)
        self.norms = nn.ModuleList([nn.LayerNorm(embed_dims) for _ in range(3)])

    def execute(self, x: jt.Var, pos: jt.Var, memory: jt.Var, shapes, refs: jt.Var, mask=None) -> jt.Var:
        q = x + pos
        x = self.norms[0](x + self.self_attn(q, q, x, mask=mask))
        x = self.norms[1](x + self.cross_attn(x + pos, memory, shapes, refs))
        return self.norms[2](self.ffn(x))


class DinoTransformerDecoder(nn.Module):
    def __init__(self, num_layers: int = 6, layer_cfg=None, **kwargs):
        super().__init__()
        layer_cfg = layer_cfg or {}
        self_attn = layer_cfg.get('self_attn_cfg', {})
        cross_attn = layer_cfg.get('cross_attn_cfg', {})
        ffn_cfg = layer_cfg.get('ffn_cfg', {})
        self.embed_dims = int(self_attn.get('embed_dims', cross_attn.get('embed_dims', 256)))
        self.layers = nn.ModuleList([
            DinoTransformerDecoderLayer(
                embed_dims=self.embed_dims,
                num_heads=int(self_attn.get('num_heads', 8)),
                num_levels=int(cross_attn.get('num_levels', 4)),
                num_points=int(cross_attn.get('num_points', 4)),
                feedforward_channels=int(ffn_cfg.get('feedforward_channels', 2048)))
            for _ in range(int(num_layers))
        ])
        self.ref_point_head = RefPointHead(embed_dims=self.embed_dims)
        self.norm = nn.LayerNorm(self.embed_dims)

    def execute(self, query: jt.Var, memory: jt.Var, shapes, boxes: jt.Var, bbox_head):
        num_feats = self.embed_dims // 2
        for i, layer in enumerate(self.layers):
            pos = self.ref_point_head(coordinate_encoding(boxes, num_feats=num_feats))
            query = layer(query, pos, memory, shapes, boxes.unsqueeze(2))
            if i + 1 < len(self.layers):
                delta = bbox_head.reg_branches[i](query)
                boxes = (delta + inverse_sigmoid(boxes, eps=1e-3)).sigmoid()
        # Official DINO applies final regression to normalized query and entering reference.
        hidden = self.norm(query)
        logits = bbox_head.cls_branches[-2](hidden)
        boxes = (bbox_head.reg_branches[-2](hidden) + inverse_sigmoid(boxes)).sigmoid()
        return logits, boxes


class CdnQueryGenerator(nn.Module):
    """Contrastive denoising query generator matching MMDetection state_dict layout."""

    def __init__(self, num_classes: int, embed_dims: int = 256,
                 label_noise_scale: float = 0.5, box_noise_scale: float = 1.0,
                 group_cfg=None, **kwargs):
        super().__init__()
        self.num_classes = int(num_classes)
        self.embed_dims = int(embed_dims)
        self.label_noise_scale = float(label_noise_scale)
        self.box_noise_scale = float(box_noise_scale)
        self.group_cfg = dict(group_cfg or {})
        self.label_embedding = nn.Embedding(self.num_classes, self.embed_dims)


def init_transformer_weights(model) -> None:
    """Initialize DINO / Grounding DINO transformer weights to match MMDetection."""
    for module in (model.encoder, model.decoder):
        for param in module.parameters():
            if param.ndim > 1:
                jt.init.xavier_uniform_(param)
    for layer in model.modules():
        if isinstance(layer, MultiScaleDeformableAttention):
            layer.init_weights()
    jt.init.xavier_uniform_(model.query_embedding.weight)
    jt.init.xavier_uniform_(model.memory_trans_fc.weight)
    jt.init.constant_(model.memory_trans_fc.bias, 0.0)
    jt.init.gauss_(model.level_embed, std=1.0)
    for reg in model.bbox_head.reg_branches:
        jt.init.constant_(reg[-1].weight, 0.0)
        jt.init.constant_(reg[-1].bias, 0.0)
