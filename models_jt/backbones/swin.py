"""Swin Transformer backbone in native Jittor matching ``models/backbones/swin.py``."""

from functools import lru_cache

import jittor as jt
from jittor import nn
import numpy as np


def _window_partition(x: jt.Var, window_size: int) -> jt.Var:
    batch, height, width, channels = x.shape
    ws = window_size
    return (x.reshape(batch, height // ws, ws, width // ws, ws, channels)
            .permute(0, 1, 3, 2, 4, 5)
            .reshape(-1, ws * ws, channels))


def _cyclic_shift(x: jt.Var, shift: int) -> jt.Var:
    x = jt.concat((x[:, -shift:], x[:, :-shift]), dim=1)
    return jt.concat((x[:, :, -shift:], x[:, :, :-shift]), dim=2)


def _pad_nhwc(x: jt.Var, multiple: int) -> jt.Var:
    height, width = x.shape[1:3]
    if height % multiple or width % multiple:
        x = nn.pad(x.permute(0, 3, 1, 2), (0, -width % multiple, 0, -height % multiple))
        x = x.permute(0, 2, 3, 1)
    return x


@lru_cache(maxsize=64)
def _shift_mask_np(height: int, width: int, window_size: int, shift_size: int) -> np.ndarray:
    sections = (slice(None, -window_size), slice(-window_size, -shift_size), slice(-shift_size, None))
    groups = np.empty((height, width), dtype=np.int8)
    for row, rows in enumerate(sections):
        for col, cols in enumerate(sections):
            groups[rows, cols] = 3 * row + col
    groups = (groups.reshape(height // window_size, window_size,
                             width // window_size, window_size)
              .transpose(0, 2, 1, 3)
              .reshape(-1, window_size * window_size))
    return np.where(groups[:, :, None] == groups[:, None, :], 0.0, -100.0).astype(np.float32)


class _PatchEmbed(nn.Module):
    def __init__(self, in_channels: int, embed_dims: int, patch_size: int = 4, patch_norm: bool = True):
        super().__init__()
        self.patch_size = int(patch_size)
        self.projection = nn.Conv2d(in_channels, embed_dims, self.patch_size, stride=self.patch_size)
        self.norm = nn.LayerNorm(embed_dims) if patch_norm else None

    def execute(self, image: jt.Var) -> jt.Var:
        height, width = image.shape[-2:]
        ps = self.patch_size
        if height % ps or width % ps:
            image = nn.pad(image, (0, -width % ps, 0, -height % ps))
        x = self.projection(image).permute(0, 2, 3, 1)
        if self.norm is not None:
            x = self.norm(x)
        return x


class WindowAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, window_size: int = 7, qkv_bias: bool = True):
        super().__init__()
        self.heads = int(num_heads)
        self.window_size = int(window_size)
        self.qkv = nn.Linear(dim, 3 * dim, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)
        table_len = (2 * self.window_size - 1) ** 2
        self.relative_position_bias_table = jt.zeros((table_len, self.heads))
        coords = np.indices((self.window_size, self.window_size)).reshape(2, -1)
        offsets = coords[:, :, None] - coords[:, None, :] + (self.window_size - 1)
        rel_index = offsets[0] * (2 * self.window_size - 1) + offsets[1]
        self.relative_position_index = jt.array(rel_index).int64().stop_grad()

    def execute(self, x: jt.Var, mask=None) -> jt.Var:
        windows, tokens, dim = x.shape
        head_dim = dim // self.heads
        qkv = self.qkv(x).reshape(windows, tokens, 3, self.heads, head_dim).permute(2, 0, 3, 1, 4)
        scores = jt.matmul(qkv[0] * (head_dim ** -0.5), qkv[1].permute(0, 1, 3, 2))
        bias = self.relative_position_bias_table[self.relative_position_index.reshape(-1)]
        scores = scores + bias.reshape(tokens, tokens, self.heads).permute(2, 0, 1)
        if mask is not None:
            n = mask.shape[0]
            scores = (scores.reshape(-1, n, self.heads, tokens, tokens) + mask[:, None]).reshape(
                windows, self.heads, tokens, tokens)
        result = jt.matmul(nn.softmax(scores, dim=-1), qkv[2])
        return self.proj(result.permute(0, 2, 1, 3).reshape(windows, tokens, dim))


class ShiftedWindow(nn.Module):
    def __init__(self, dim: int, num_heads: int, shift: bool, window_size: int = 7, qkv_bias: bool = True):
        super().__init__()
        self.window_size = int(window_size)
        self.shift_size = self.window_size // 2 if shift else 0
        self.w_msa = WindowAttention(dim, num_heads, window_size=self.window_size, qkv_bias=qkv_bias)

    def execute(self, x: jt.Var) -> jt.Var:
        batch, height, width, dim = x.shape
        ws = self.window_size
        x = _pad_nhwc(x, ws)
        ph, pw = x.shape[1:3]
        mask = None
        if self.shift_size > 0:
            x = _cyclic_shift(x, -self.shift_size)
            mask = jt.array(_shift_mask_np(ph, pw, ws, self.shift_size)).stop_grad()
        x = self.w_msa(_window_partition(x, ws), mask)
        x = (x.reshape(batch, ph // ws, pw // ws, ws, ws, dim)
             .permute(0, 1, 3, 2, 4, 5)
             .reshape(batch, ph, pw, dim))
        if self.shift_size > 0:
            x = _cyclic_shift(x, self.shift_size)
        return x[:, :height, :width]


class _SwinFFN(nn.Module):
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Sequential(nn.Linear(dim, hidden_dim), nn.GELU()),
            nn.Linear(hidden_dim, dim))

    def execute(self, x: jt.Var) -> jt.Var:
        return self.layers(x)


class SwinBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, shift: bool, drop_path: float,
                 window_size: int = 7, mlp_ratio: float = 4.0, qkv_bias: bool = True):
        super().__init__()
        self.drop_path = float(drop_path)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.attn = ShiftedWindow(dim, num_heads, shift, window_size=window_size, qkv_bias=qkv_bias)
        self.ffn = _SwinFFN(dim, int(dim * mlp_ratio))

    def residual(self, branch: jt.Var) -> jt.Var:
        if self.is_training() and self.drop_path > 0.0:
            keep = 1.0 - self.drop_path
            mask = (jt.rand((branch.shape[0], 1, 1, 1)) < keep).float32()
            return branch * mask / keep
        return branch

    def execute(self, x: jt.Var) -> jt.Var:
        x = x + self.residual(self.attn(self.norm1(x)))
        return x + self.residual(self.ffn(self.norm2(x)))


class PatchMerging(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(4 * dim)
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)

    def execute(self, x: jt.Var) -> jt.Var:
        x = _pad_nhwc(x, 2)
        batch, height, width, dim = x.shape
        # Match MMDetection nn.Unfold ordering across the four 2x2 offsets.
        x = (x.reshape(batch, height // 2, 2, width // 2, 2, dim)
             .permute(0, 1, 3, 5, 2, 4)
             .reshape(batch, height // 2, width // 2, 4 * dim))
        return self.reduction(self.norm(x))


class _SwinStage(nn.Module):
    def __init__(self, dim: int, depth: int, num_heads: int, drop_paths,
                 window_size: int, mlp_ratio: float, qkv_bias: bool, downsample: bool):
        super().__init__()
        self.blocks = nn.Sequential([
            SwinBlock(dim, num_heads, bool(j % 2), drop_paths[j],
                      window_size=window_size, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias)
            for j in range(depth)
        ])
        self.downsample = PatchMerging(dim) if downsample else None

    def execute(self, x: jt.Var):
        out = self.blocks(x)
        down = self.downsample(out) if self.downsample is not None else out
        return out, down


class SwinTransformer(nn.Module):
    """Windowed Swin Transformer backbone compatible with MMDetection configs."""

    def __init__(self,
                 in_channels: int = 3,
                 embed_dims: int = 96,
                 patch_size: int = 4,
                 window_size: int = 7,
                 mlp_ratio: float = 4.0,
                 depths=(2, 2, 6, 2),
                 num_heads=(3, 6, 12, 24),
                 qkv_bias: bool = True,
                 drop_path_rate: float = 0.2,
                 patch_norm: bool = True,
                 out_indices=(1, 2, 3),
                 **kwargs) -> None:
        super().__init__()
        self.out_indices = tuple(out_indices)
        self.patch_embed = _PatchEmbed(
            in_channels, int(embed_dims), patch_size=patch_size, patch_norm=patch_norm)

        depths = tuple(int(d) for d in depths)
        num_heads = tuple(int(h) for h in num_heads)
        rates = np.linspace(0.0, float(drop_path_rate), sum(depths))
        stages = []
        offset = 0
        for i, (depth, heads) in enumerate(zip(depths, num_heads)):
            dim = int(embed_dims) * (2 ** i)
            stage = _SwinStage(
                dim=dim,
                depth=depth,
                num_heads=heads,
                drop_paths=rates[offset:offset + depth],
                window_size=window_size,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                downsample=(i < len(depths) - 1))
            offset += depth
            if i in self.out_indices:
                setattr(self, f'norm{i}', nn.LayerNorm(dim))
            stages.append(stage)
        self.stages = nn.ModuleList(stages)

    def execute(self, image: jt.Var):
        x = self.patch_embed(image)
        outputs = []
        for i, stage in enumerate(self.stages):
            out, x = stage(x)
            if i in self.out_indices:
                outputs.append(getattr(self, f'norm{i}')(out).permute(0, 3, 1, 2))
        return tuple(outputs)
