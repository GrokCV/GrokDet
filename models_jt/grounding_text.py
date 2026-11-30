"""BERT-base text encoder and sub-sentence masks for COCO class prompts."""
import re
from pathlib import Path

import numpy as np
import jittor as jt
from jittor import nn


def encode_class_prompt(vocab_path, class_names):
    """Tokenize the plain ASCII COCO class prompt with uncased WordPiece."""
    vocab = {token: i for i, token in enumerate(Path(vocab_path).read_text(encoding='utf8').splitlines())}
    ids = [vocab['[CLS]']]
    spans = []
    for label in class_names:
        label = re.sub(r'\(.*\)', '', label).replace('_', ' ').strip().lower()
        if not re.fullmatch(r'[a-z0-9 ]+', label):
            raise ValueError(f'Expected a plain COCO class name, got {label!r}')
        start = len(ids)
        for word in label.split():
            pieces = []
            offset = 0
            while offset < len(word):
                end = len(word)
                while end > offset:
                    part = ('' if offset == 0 else '##') + word[offset:end]
                    if part in vocab:
                        break
                    end -= 1
                if end == offset:
                    pieces = [vocab['[UNK]']]
                    break
                pieces.append(vocab[part])
                offset = end
            ids.extend(pieces)
        spans.append((start, len(ids)))
        ids.append(vocab['.'])
    ids.append(vocab['[SEP]'])
    length = len(ids)
    if not spans or length > 256:
        raise ValueError('Expected a nonempty class prompt with at most 256 WordPieces')
    mask = np.eye(length, dtype=bool)
    positions = np.zeros(length, dtype='int32')
    token_to_class = np.zeros((length, len(spans)), dtype='float32')
    for i, (start, end) in enumerate(spans):
        # Include the trailing period in attention, exclude it from the class score.
        mask[start:end + 1, start:end + 1] = True
        positions[start:end + 1] = np.arange(end - start + 1)
        token_to_class[start:end, i] = 1. / (end - start)
    return np.array([ids], dtype='int32'), positions[None], mask[None], token_to_class


class BertLayer(nn.Module):
    def __init__(self):
        self.dropout = nn.Dropout(.1)
        self.attention = nn.Module()
        projections = nn.Module()
        for name in ('query', 'key', 'value'):
            setattr(projections, name, nn.Linear(768, 768))
        setattr(self.attention, 'self', projections)
        self.attention.output = nn.Module()
        self.attention.output.dense = nn.Linear(768, 768)
        self.attention.output.LayerNorm = nn.LayerNorm(768, eps=1e-12)
        self.intermediate = nn.Module()
        self.intermediate.dense = nn.Linear(768, 3072)
        self.output = nn.Module()
        self.output.dense = nn.Linear(3072, 768)
        self.output.LayerNorm = nn.LayerNorm(768, eps=1e-12)

    def execute(self, x, allowed):
        projections = self.attention.self
        batch, length, _ = x.shape

        def project(layer):
            return layer(x).reshape(batch, length, 12, 64).permute(0, 2, 1, 3)

        scores = jt.matmul(project(projections.query), project(projections.key).permute(0, 1, 3, 2)) / 8.
        weights = nn.softmax(jt.where(allowed[:, None], scores, -1e30), dim=-1)
        context = jt.matmul(self.dropout(weights), project(projections.value))
        context = context.permute(0, 2, 1, 3).reshape(batch, length, 768)
        output = self.attention.output
        x = output.LayerNorm(x + self.dropout(output.dense(context)))
        hidden = nn.gelu(self.intermediate.dense(x))
        return self.output.LayerNorm(x + self.dropout(self.output.dense(hidden)))


class GroundingBert(nn.Module):
    """Use all language weights from the detector's fine-tuned checkpoint."""

    def __init__(self):
        self.dropout = nn.Dropout(.1)
        self.language_backbone = nn.Module()
        self.language_backbone.body = nn.Module()
        bert = nn.Module()
        self.language_backbone.body.model = bert
        bert.embeddings = nn.Module()
        bert.embeddings.word_embeddings = nn.Embedding(30522, 768)
        bert.embeddings.position_embeddings = nn.Embedding(512, 768)
        bert.embeddings.token_type_embeddings = nn.Embedding(2, 768)
        bert.embeddings.LayerNorm = nn.LayerNorm(768, eps=1e-12)
        bert.embeddings.position_ids = jt.arange(512).int64().reshape(1, 512).stop_grad()
        bert.encoder = nn.Module()
        bert.encoder.layer = nn.ModuleList([BertLayer() for _ in range(12)])

    def execute(self, tokens, positions, allowed):
        bert = self.language_backbone.body.model
        emb = bert.embeddings
        x = emb.word_embeddings(tokens) + emb.token_type_embeddings.weight[0] + emb.position_embeddings(positions)
        x = self.dropout(emb.LayerNorm(x))
        for layer in bert.encoder.layer:
            x = layer(x, allowed)
        return x
