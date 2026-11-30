"""Jittor transformer layers shared by DINO and Grounding DINO.

The detector processes each resized image at its unpadded dimensions. Module
names follow the official state dict, including packed Q/K/V projections.
"""
import math

import jittor as jt
import numpy as np
from jittor import nn


class ConvGN(nn.Module):
    def __init__(self, channels, kernel, stride, bias):
        self.conv = nn.Conv2d(channels, 256, kernel, stride=stride,
                              padding=kernel // 2, bias=bias)
        self.gn = nn.GroupNorm(32, 256)

    def execute(self, x):
        return self.gn(self.conv(x))


class ChannelMapper(nn.Module):
    def __init__(self, in_channels, bias=False):
        self.convs = nn.ModuleList([ConvGN(c, 1, 1, bias) for c in in_channels])
        self.extra_convs = nn.ModuleList([ConvGN(in_channels[-1], 3, 2, bias)])

    def execute(self, features):
        projected = [conv(x) for conv, x in zip(self.convs, features)]
        return projected + [self.extra_convs[0](features[-1])]


def coordinate_encoding(coords, temperature=10000):
    """Encode normalized xy or cxcywh, with y embedded before x."""
    frequencies = temperature ** (jt.arange(64).float32() / 64)
    order = (1, 0) if coords.shape[-1] == 2 else (1, 0, 2, 3)
    parts = []
    for axis in order:
        phase = coords[..., axis:axis + 1] * (2 * math.pi) / frequencies
        parts.append(jt.stack((phase.sin(), phase.cos()), dim=-1)
                     .reshape((*coords.shape[:-1], 128)))
    return jt.concat(parts, dim=-1)


def prepare_pyramid(features, level_embed):
    """Flatten features and construct unpadded reference points and proposals."""
    values, positions, refs, proposals, shapes = [], [], [], [], []
    valid_masks = []
    for level, feature in enumerate(features):
        batch, channels, height, width = feature.shape
        if batch != 1:
            raise ValueError("DINO feature pyramids are built for one unpadded image at a time")
        shapes.append((height, width))
        values.append(feature.reshape((batch, channels, -1)).transpose(0, 2, 1))
        y, x = jt.meshgrid(jt.arange(height).float32(), jt.arange(width).float32())
        xy = jt.stack((x, y), dim=-1).reshape((1, -1, 2))
        wh = jt.array([width, height]).float32()
        positions.append(coordinate_encoding((xy + 1) / (wh + 1e-6), 20)
                         + level_embed[level])
        ref = (xy + 0.5) / wh
        refs.append(ref.unsqueeze(2))
        size = jt.ones_like(ref) * (0.05 * 2**level)
        box = jt.concat((ref, size), dim=-1)
        # CUDA fast division can place e.g. 49.5/50 just below 0.99, admitting
        # an entire border row that MMDetection excludes. Derive the mask once
        # from the feature geometry in IEEE float32, independent of the device.
        center_x = (np.arange(width, dtype=np.float32) + np.float32(.5)) / np.float32(width)
        center_y = (np.arange(height, dtype=np.float32) + np.float32(.5)) / np.float32(height)
        valid_x = (center_x > np.float32(.01)) & (center_x < np.float32(.99))
        valid_y = (center_y > np.float32(.01)) & (center_y < np.float32(.99))
        valid = jt.array((valid_y[:, None] & valid_x[None, :]).reshape(1, -1, 1))
        valid_masks.append(valid)
        proposals.append(jt.where(valid, (box / (1 - box)).log(), float('inf')))
    return (jt.concat(values, 1), jt.concat(positions, 1), shapes,
            jt.concat(refs, 1), jt.concat(proposals, 1), jt.concat(valid_masks, 1))


class DeformAttention(nn.Module):
    """Four-level deformable attention using half-pixel bilinear sampling."""
    def __init__(self):
        self.sampling_offsets = nn.Linear(256, 8 * 4 * 4 * 2)
        self.attention_weights = nn.Linear(256, 8 * 4 * 4)
        self.value_proj = nn.Linear(256, 256)
        self.output_proj = nn.Linear(256, 256)

    def init_weights(self):
        for layer in (self.value_proj, self.output_proj):
            jt.init.xavier_uniform_(layer.weight)
            jt.init.constant_(layer.bias, 0.)
        jt.init.constant_(self.sampling_offsets.weight, 0.)
        jt.init.constant_(self.attention_weights.weight, 0.)
        jt.init.constant_(self.attention_weights.bias, 0.)
        theta = np.arange(8) * (2. * np.pi / 8)
        directions = np.stack((np.cos(theta), np.sin(theta)), axis=1)
        directions /= np.abs(directions).max(axis=1, keepdims=True)
        grid = directions[:, None, None, :] * np.ones((1, 4, 1, 1)) * np.arange(1, 5)[None, None, :, None]
        self.sampling_offsets.bias.assign(jt.array(grid.astype(np.float32).reshape(-1)))

    def execute(self, query, value, shapes, references):
        batch, queries, _ = query.shape
        heads, levels, points, depth = 8, 4, 4, 32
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
        grids = 2 * locations - 1
        start = 0
        total = None
        for level, (h, w) in enumerate(shapes):
            end = start + h * w
            feat = values[:, start:end].transpose(0, 2, 3, 1).reshape((batch * heads, depth, h, w))
            grid = grids[:, :, :, level].transpose(0, 2, 1, 3, 4)
            sampled = nn.grid_sample(feat, grid.reshape((batch * heads, queries, points, 2)),
                                     mode='bilinear', padding_mode='zeros', align_corners=False)
            sampled = sampled.reshape((batch, heads, depth, queries, points)).transpose(0, 3, 1, 2, 4)
            contribution = (sampled * weights[:, :, :, level, None, :]).sum(-1)
            total = contribution if total is None else total + contribution
            start = end
        return self.output_proj(total.reshape((batch, queries, 256)))


class PackedAttention(nn.Module):
    def __init__(self, heads):
        self.heads = heads
        self.in_proj_weight = jt.zeros((768, 256))
        self.in_proj_bias = jt.zeros((768,))
        self.out_proj = nn.Linear(256, 256)

    def execute(self, query, key, value, mask):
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
    def __init__(self, heads=8):
        self.attn = PackedAttention(heads)

    def execute(self, query, key, value, mask=None):
        return self.attn(query, key, value, mask)


class FFN(nn.Module):
    def __init__(self, hidden=2048):
        self.layers = nn.Sequential(nn.Sequential(nn.Linear(256, hidden), nn.ReLU()),
                                    nn.Linear(hidden, 256))

    def execute(self, x):
        return x + self.layers(x)


class EncoderLayer(nn.Module):
    def __init__(self):
        self.self_attn = DeformAttention()
        self.ffn = FFN()
        self.norms = nn.ModuleList([nn.LayerNorm(256) for _ in range(2)])

    def execute(self, value, position, shapes, references):
        x = self.norms[0](value + self.self_attn(value + position, value, shapes, references))
        return self.norms[1](self.ffn(x))


class RefPointHead(nn.Module):
    def __init__(self):
        self.layers = nn.ModuleList([nn.Linear(512, 256), nn.Linear(256, 256)])

    def execute(self, encoding):
        return self.layers[1](nn.relu(self.layers[0](encoding)))


class RegressionHead(nn.Sequential):
    def __init__(self):
        super().__init__(nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 256),
                         nn.ReLU(), nn.Linear(256, 4))


def init_transformer_weights(model):
    for module in (model.encoder, model.decoder):
        for p in module.parameters():
            if p.ndim > 1:
                jt.init.xavier_uniform_(p)
    for layer in model.modules():
        if isinstance(layer, DeformAttention):
            layer.init_weights()
    jt.init.xavier_uniform_(model.query_embedding.weight)
    jt.init.xavier_uniform_(model.memory_trans_fc.weight)
    jt.init.gauss_(model.level_embed, std=1.)
    for reg in model.bbox_head.reg_branches:
        jt.init.constant_(reg[-1].weight, 0.)
        jt.init.constant_(reg[-1].bias, 0.)


def inverse_sigmoid(x, eps=1e-5):
    x = x.clamp(0, 1)
    return (jt.maximum(x, eps) / jt.maximum(1 - x, eps)).log()


def select_proposals(logits, box_logits, count=900):
    count = min(count, logits.shape[1])
    _, indices = jt.topk(logits.max(dim=-1), count, dim=1)
    return box_logits[:, indices[0], :].sigmoid()


def top_detections(scores, boxes, image_shape, scale_factor, count=300):
    """Postprocess sigmoid class probabilities to original-image xyxy boxes."""
    height, width = image_shape[:2]
    probabilities = scores.reshape((-1,))
    best, flat = jt.topk(probabilities, min(count, probabilities.shape[0]))
    num_classes = scores.shape[-1]
    labels = flat % num_classes
    selected = boxes[0, flat // num_classes]
    corners = jt.concat((selected[:, :2] - selected[:, 2:] * 0.5,
                         selected[:, :2] + selected[:, 2:] * 0.5), dim=-1)
    sx, sy = scale_factor[:2]
    return (corners.clamp(0, 1) * jt.array([width/sx, height/sy, width/sx, height/sy]).float32(),
            best, labels)
