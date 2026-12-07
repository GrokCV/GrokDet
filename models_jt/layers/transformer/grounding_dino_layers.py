"""Grounding DINO vision-language transformer layers in native Jittor."""

import math

import jittor as jt
from jittor import nn

from .dino_layers import (DeformableDetrTransformerEncoderLayer, FFN,
                          MultiScaleDeformableAttention, RefPointHead,
                          SelfAttention, coordinate_encoding, inverse_sigmoid)


class BiMultiHeadAttention(nn.Module):
    """Bidirectional vision-language cross-attention preserving official weight names."""

    def __init__(self, v_dim: int = 256, l_dim: int = 256, embed_dim: int = 1024,
                 num_heads: int = 4, dropout: float = 0.1, **kwargs):
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.embed_dim // self.num_heads
        self.scale = self.head_dim ** -0.5
        self.dropout = nn.Dropout(dropout)
        self.v_proj = nn.Linear(v_dim, self.embed_dim)
        self.l_proj = nn.Linear(l_dim, self.embed_dim)
        self.values_v_proj = nn.Linear(v_dim, self.embed_dim)
        self.values_l_proj = nn.Linear(l_dim, self.embed_dim)
        self.out_v_proj = nn.Linear(self.embed_dim, v_dim)
        self.out_l_proj = nn.Linear(self.embed_dim, l_dim)

    def execute(self, vision: jt.Var, text: jt.Var):
        def split(x):
            return x.reshape(x.shape[0], x.shape[1], self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        def attend(scores, values, projection):
            context = jt.matmul(self.dropout(nn.softmax(scores, dim=-1)), split(values)).permute(0, 2, 1, 3)
            return projection(context.reshape(context.shape[0], context.shape[1], self.embed_dim))

        q = split(self.v_proj(vision)) * self.scale
        k = split(self.l_proj(text))
        scores = jt.matmul(q, k.permute(0, 1, 3, 2)).clamp(-50000.0, 50000.0)
        reverse = scores.permute(0, 1, 3, 2)
        reverse = (reverse - reverse.max(-1, keepdims=True)).clamp(-50000.0, 50000.0)
        return (attend(scores, self.values_l_proj(text), self.out_v_proj),
                attend(reverse, self.values_v_proj(vision), self.out_l_proj))


class SingleScaleBiAttentionBlock(nn.Module):
    def __init__(self, v_dim: int = 256, l_dim: int = 256, embed_dim: int = 1024,
                 num_heads: int = 4, init_values: float = 1e-4, dropout: float = 0.1, **kwargs):
        super().__init__()
        self.layer_norm_v = nn.LayerNorm(v_dim)
        self.layer_norm_l = nn.LayerNorm(l_dim)
        self.gamma_v = jt.full((v_dim,), float(init_values))
        self.gamma_l = jt.full((l_dim,), float(init_values))
        self.attn = BiMultiHeadAttention(
            v_dim=v_dim, l_dim=l_dim, embed_dim=embed_dim,
            num_heads=num_heads, dropout=dropout)

    def execute(self, vision: jt.Var, text: jt.Var):
        vision, text = self.layer_norm_v(vision), self.layer_norm_l(text)
        dv, dl = self.attn(vision, text)
        return vision + dv * self.gamma_v, text + dl * self.gamma_l


class TextEncoderLayer(nn.Module):
    def __init__(self, embed_dims: int = 256, num_heads: int = 4,
                 feedforward_channels: int = 1024, **kwargs):
        super().__init__()
        self.self_attn = SelfAttention(embed_dims=embed_dims, num_heads=num_heads)
        self.ffn = FFN(embed_dims=embed_dims, feedforward_channels=feedforward_channels)
        self.norms = nn.ModuleList([nn.LayerNorm(embed_dims) for _ in range(2)])

    def execute(self, text: jt.Var, position: jt.Var, allowed: jt.Var) -> jt.Var:
        q = text + position
        x = self.norms[0](text + self.self_attn(q, q, text, mask=(allowed == 0)))
        return self.norms[1](self.ffn(x))


class GroundingDinoTransformerEncoder(nn.Module):
    """Multi-modal encoder fusing vision and text streams across encoder layers."""

    def __init__(self, num_layers: int = 6, layer_cfg=None,
                 text_layer_cfg=None, fusion_layer_cfg=None, **kwargs):
        super().__init__()
        layer_cfg = layer_cfg or {}
        text_layer_cfg = text_layer_cfg or {}
        fusion_layer_cfg = fusion_layer_cfg or {}

        vis_attn = layer_cfg.get('self_attn_cfg', {})
        vis_ffn = layer_cfg.get('ffn_cfg', {})
        txt_attn = text_layer_cfg.get('self_attn_cfg', {})
        txt_ffn = text_layer_cfg.get('ffn_cfg', {})

        self.embed_dims = int(vis_attn.get('embed_dims', 256))
        self.layers = nn.ModuleList([
            DeformableDetrTransformerEncoderLayer(
                embed_dims=self.embed_dims,
                num_heads=int(vis_attn.get('num_heads', 8)),
                num_levels=int(vis_attn.get('num_levels', 4)),
                num_points=int(vis_attn.get('num_points', 4)),
                feedforward_channels=int(vis_ffn.get('feedforward_channels', 2048)))
            for _ in range(int(num_layers))
        ])
        self.text_layers = nn.ModuleList([
            TextEncoderLayer(
                embed_dims=int(txt_attn.get('embed_dims', self.embed_dims)),
                num_heads=int(txt_attn.get('num_heads', 4)),
                feedforward_channels=int(txt_ffn.get('feedforward_channels', 1024)))
            for _ in range(int(num_layers))
        ])
        self.fusion_layers = nn.ModuleList([
            SingleScaleBiAttentionBlock(**fusion_layer_cfg)
            for _ in range(int(num_layers))
        ])

    def execute(self, vision: jt.Var, position: jt.Var, shapes, references: jt.Var,
                text: jt.Var, position_ids: jt.Var, allowed: jt.Var,
                key_padding_mask=None):
        half = self.embed_dims // 2
        freq = 10000.0 ** (jt.arange(half).float32() / float(half))
        phase = position_ids.float32().unsqueeze(-1) * (2.0 * math.pi) / freq
        text_pos = jt.stack((phase.sin(), phase.cos()), dim=-1).reshape(
            position_ids.shape[0], -1, self.embed_dims)
        for i, layer in enumerate(self.layers):
            vision, text = self.fusion_layers[i](vision, text)
            text = self.text_layers[i](text, text_pos, allowed)
            vision = layer(
                vision, position, shapes, references, key_padding_mask=key_padding_mask)
        return vision, text


class GroundingDinoTransformerDecoderLayer(nn.Module):
    def __init__(self, embed_dims: int = 256, num_heads: int = 8,
                 text_num_heads: int = 8, num_levels: int = 4, num_points: int = 4,
                 feedforward_channels: int = 2048, **kwargs):
        super().__init__()
        self.self_attn = SelfAttention(embed_dims=embed_dims, num_heads=num_heads)
        self.cross_attn_text = SelfAttention(embed_dims=embed_dims, num_heads=text_num_heads)
        self.cross_attn = MultiScaleDeformableAttention(
            embed_dims=embed_dims, num_heads=num_heads,
            num_levels=num_levels, num_points=num_points)
        self.ffn = FFN(embed_dims=embed_dims, feedforward_channels=feedforward_channels)
        self.norms = nn.ModuleList([nn.LayerNorm(embed_dims) for _ in range(4)])

    def execute(self, query: jt.Var, pos: jt.Var, memory: jt.Var, shapes,
                reference: jt.Var, text: jt.Var, mask=None,
                valid_ratios=None, memory_mask=None) -> jt.Var:
        q = query + pos
        x = self.norms[0](query + self.self_attn(q, q, query, mask=mask))
        x = self.norms[1](x + self.cross_attn_text(x + pos, text, text))
        refs = reference.unsqueeze(2)
        if valid_ratios is not None:
            ratios_4d = jt.concat((valid_ratios, valid_ratios), dim=-1)[:, None, :, :]
            refs = refs * ratios_4d
        x = self.norms[2](
            x + self.cross_attn(
                x + pos, memory, shapes, refs, key_padding_mask=memory_mask))
        return self.norms[3](self.ffn(x))


class GroundingDinoTransformerDecoder(nn.Module):
    def __init__(self, num_layers: int = 6, layer_cfg=None, **kwargs):
        super().__init__()
        layer_cfg = layer_cfg or {}
        self_attn = layer_cfg.get('self_attn_cfg', {})
        text_attn = layer_cfg.get('cross_attn_text_cfg', {})
        cross_attn = layer_cfg.get('cross_attn_cfg', {})
        ffn_cfg = layer_cfg.get('ffn_cfg', {})
        self.embed_dims = int(self_attn.get('embed_dims', 256))
        self.layers = nn.ModuleList([
            GroundingDinoTransformerDecoderLayer(
                embed_dims=self.embed_dims,
                num_heads=int(self_attn.get('num_heads', 8)),
                text_num_heads=int(text_attn.get('num_heads', 8)),
                num_levels=int(cross_attn.get('num_levels', 4)),
                num_points=int(cross_attn.get('num_points', 4)),
                feedforward_channels=int(ffn_cfg.get('feedforward_channels', 2048)))
            for _ in range(int(num_layers))
        ])
        self.ref_point_head = RefPointHead(embed_dims=self.embed_dims)
        self.norm = nn.LayerNorm(self.embed_dims)

    def execute(self, query: jt.Var, memory: jt.Var, shapes, reference: jt.Var,
                text: jt.Var, bbox_head, valid_ratios=None, memory_mask=None):
        num_feats = self.embed_dims // 2
        reg = bbox_head.reg_branches
        for i, layer in enumerate(self.layers):
            query_pos = self.ref_point_head(coordinate_encoding(reference, num_feats=num_feats))
            query = layer(
                query, query_pos, memory, shapes, reference, text,
                valid_ratios=valid_ratios, memory_mask=memory_mask)
            if i + 1 < len(self.layers):
                reference = (reg[i](query) + inverse_sigmoid(reference, eps=1e-3)).sigmoid()
        hidden = self.norm(query)
        boxes = (reg[-2](hidden) + inverse_sigmoid(reference)).sigmoid()
        logits = bbox_head.cls_branches[-2](hidden, text)
        return logits, boxes
