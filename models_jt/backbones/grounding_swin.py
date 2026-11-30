"""Windowed Swin-T with MMDetection patch-unfold weight ordering."""
import numpy as np
import jittor as jt
from jittor import nn


def window_partition(x):
    batch, height, width, channels = x.shape
    return (x.reshape(batch, height // 7, 7, width // 7, 7, channels)
            .permute(0, 1, 3, 2, 4, 5).reshape(-1, 49, channels))


def cyclic_shift(x, shift):
    x = jt.concat((x[:, -shift:], x[:, :-shift]), dim=1)
    return jt.concat((x[:, :, -shift:], x[:, :, :-shift]), dim=2)


def pad_nhwc(x, multiple):
    height, width = x.shape[1:3]
    if height % multiple or width % multiple:
        x = nn.pad(x.permute(0, 3, 1, 2), (0, -width % multiple, 0, -height % multiple))
        x = x.permute(0, 2, 3, 1)
    return x


def shift_mask(height, width):
    sections = (slice(None, -7), slice(-7, -3), slice(-3, None))
    groups = np.empty((height, width), dtype=np.int8)
    for row, rows in enumerate(sections):
        for col, cols in enumerate(sections):
            groups[rows, cols] = 3 * row + col
    groups = groups.reshape(height // 7, 7, width // 7, 7).transpose(0, 2, 1, 3).reshape(-1, 49)
    return jt.array(np.where(groups[:, :, None] == groups[:, None, :], 0., -100.).astype('float32'))


class WindowAttention(nn.Module):
    def __init__(self, dim, heads):
        self.heads = heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.relative_position_bias_table = jt.zeros((169, heads))
        coords = np.indices((7, 7)).reshape(2, -1)
        offsets = coords[:, :, None] - coords[:, None, :] + 6
        self.relative_position_index = jt.array(offsets[0] * 13 + offsets[1]).int64().stop_grad()

    def execute(self, x, mask):
        windows, tokens, dim = x.shape
        head_dim = dim // self.heads
        qkv = self.qkv(x).reshape(windows, tokens, 3, self.heads, head_dim).permute(2, 0, 3, 1, 4)
        scores = jt.matmul(qkv[0] * head_dim ** -0.5, qkv[1].permute(0, 1, 3, 2))
        bias = self.relative_position_bias_table[self.relative_position_index.reshape(-1)]
        scores = scores + bias.reshape(tokens, tokens, self.heads).permute(2, 0, 1)
        if mask is not None:
            n = mask.shape[0]
            scores = (scores.reshape(-1, n, self.heads, tokens, tokens) + mask[:, None]).reshape(
                windows, self.heads, tokens, tokens)
        result = jt.matmul(nn.softmax(scores, dim=-1), qkv[2])
        return self.proj(result.permute(0, 2, 1, 3).reshape(windows, tokens, dim))


class ShiftedWindow(nn.Module):
    def __init__(self, dim, heads, shift):
        self.w_msa = WindowAttention(dim, heads)
        self.shift = shift

    def execute(self, x):
        batch, height, width, dim = x.shape
        x = pad_nhwc(x, 7)
        ph, pw = x.shape[1:3]
        mask = None
        if self.shift:
            x = cyclic_shift(x, -3)
            mask = shift_mask(ph, pw)
        x = self.w_msa(window_partition(x), mask)
        x = (x.reshape(batch, ph // 7, pw // 7, 7, 7, dim)
             .permute(0, 1, 3, 2, 4, 5).reshape(batch, ph, pw, dim))
        if self.shift:
            x = cyclic_shift(x, 3)
        return x[:, :height, :width]


class SwinBlock(nn.Module):
    def __init__(self, dim, heads, shift, drop_path):
        self.drop_path = drop_path
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.attn = ShiftedWindow(dim, heads, shift)
        self.ffn = nn.Module()
        self.ffn.layers = nn.Sequential(
            nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU()), nn.Linear(4 * dim, dim))

    def residual(self, branch):
        if self.is_training() and self.drop_path:
            keep = 1. - self.drop_path
            mask = jt.rand((branch.shape[0], 1, 1, 1)) < keep
            return branch * mask / keep
        return branch

    def execute(self, x):
        x = x + self.residual(self.attn(self.norm1(x)))
        return x + self.residual(self.ffn.layers(self.norm2(x)))


class PatchMerging(nn.Module):
    def __init__(self, dim):
        self.norm = nn.LayerNorm(4 * dim)
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)

    def execute(self, x):
        x = pad_nhwc(x, 2)
        batch, height, width, dim = x.shape
        # nn.Unfold lists all four offsets within each channel.
        x = (x.reshape(batch, height // 2, 2, width // 2, 2, dim)
             .permute(0, 1, 3, 5, 2, 4).reshape(batch, height // 2, width // 2, 4 * dim))
        return self.reduction(self.norm(x))


class SwinTiny(nn.Module):
    def __init__(self, drop_path_rate=.2):
        self.patch_embed = nn.Module()
        self.patch_embed.projection = nn.Conv2d(3, 96, 4, stride=4)
        self.patch_embed.norm = nn.LayerNorm(96)
        stages = []
        depths = (2, 2, 6, 2)
        rates = np.linspace(0., drop_path_rate, sum(depths))
        for i, depth in enumerate(depths):
            dim = 96 * (2 ** i)
            stage = nn.Module()
            stage.blocks = nn.Sequential([SwinBlock(dim, 3 * 2 ** i, j % 2, rates[sum(depths[:i]) + j])
                                          for j in range(depth)])
            if i < 3:
                stage.downsample = PatchMerging(dim)
            if i > 0:
                setattr(self, f'norm{i}', nn.LayerNorm(dim))
            stages.append(stage)
        self.stages = nn.ModuleList(stages)

    def execute(self, image):
        height, width = image.shape[-2:]
        if height % 4 or width % 4:
            image = nn.pad(image, (0, -width % 4, 0, -height % 4))
        x = self.patch_embed.norm(self.patch_embed.projection(image).permute(0, 2, 3, 1))
        outputs = []
        for i, stage in enumerate(self.stages):
            x = stage.blocks(x)
            if i > 0:
                outputs.append(getattr(self, f'norm{i}')(x).permute(0, 3, 1, 2))
            if i < 3:
                x = stage.downsample(x)
        return outputs
