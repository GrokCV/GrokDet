"""BERT-base text encoder and sub-sentence masks for Grounding DINO in Jittor."""

import os
from pathlib import Path
import re

import jittor as jt
from jittor import nn
import numpy as np


def resolve_vocab(name_or_path: str, vocab_path=None) -> Path:
    """Locate uncased BERT ``vocab.txt`` from explicit path, env var, or HF cache."""
    location = vocab_path or os.environ.get('GROKDET_BERT_VOCAB') or name_or_path
    path = Path(location).expanduser()
    if path.is_file():
        return path
    if (path / 'vocab.txt').is_file():
        return path / 'vocab.txt'
    if str(location) == 'bert-base-uncased':
        try:
            from huggingface_hub import try_to_load_from_cache
        except ImportError:
            pass
        else:
            for model in ('google-bert/bert-base-uncased', 'bert-base-uncased'):
                cached = try_to_load_from_cache(model, 'vocab.txt')
                if isinstance(cached, str) and Path(cached).is_file():
                    return Path(cached)
    raise FileNotFoundError(
        f'Cannot find BERT vocab.txt at {path}. Set model.language_model.name to a local '
        'bert-base-uncased directory or GROKDET_BERT_VOCAB to its vocab.txt.')


def encode_class_prompt(vocab_path, class_names, max_tokens: int = 256):
    """Tokenize a list of class names with uncased WordPiece and sub-sentence masks."""
    vocab = {
        token: i
        for i, token in enumerate(Path(vocab_path).read_text(encoding='utf8').splitlines())
    }
    ids = [vocab['[CLS]']]
    spans = []
    for raw_label in class_names:
        label = re.sub(r'\(.*?\)', '', str(raw_label)).replace('_', ' ').strip().lower()
        words = re.findall(r'[a-z0-9]+|[^\s\w]', label)
        start = len(ids)
        for word in words:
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
    if not spans or length > max_tokens:
        raise ValueError(f'Expected a nonempty class prompt with at most {max_tokens} WordPieces')
    mask = np.eye(length, dtype=bool)
    positions = np.zeros(length, dtype=np.int32)
    token_to_class = np.zeros((length, len(spans)), dtype=np.float32)
    for i, (start, end) in enumerate(spans):
        # Include the trailing period in attention, exclude it from the class score.
        mask[start:end + 1, start:end + 1] = True
        positions[start:end + 1] = np.arange(end - start + 1)
        if end > start:
            token_to_class[start:end, i] = 1.0 / (end - start)
    return np.array([ids], dtype=np.int32), positions[None], mask[None], token_to_class


class _BertSelfAttention(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int):
        super().__init__()
        self.num_heads = int(num_heads)
        self.head_dim = hidden_size // self.num_heads
        self.query = nn.Linear(hidden_size, hidden_size)
        self.key = nn.Linear(hidden_size, hidden_size)
        self.value = nn.Linear(hidden_size, hidden_size)


class _BertSelfOutput(nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        self.dense = nn.Linear(hidden_size, hidden_size)
        self.LayerNorm = nn.LayerNorm(hidden_size, eps=1e-12)


class _BertAttention(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int):
        super().__init__()
        setattr(self, 'self', _BertSelfAttention(hidden_size, num_heads))
        self.output = _BertSelfOutput(hidden_size)


class _BertIntermediate(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.dense = nn.Linear(hidden_size, intermediate_size)


class _BertOutput(nn.Module):
    def __init__(self, intermediate_size: int, hidden_size: int):
        super().__init__()
        self.dense = nn.Linear(intermediate_size, hidden_size)
        self.LayerNorm = nn.LayerNorm(hidden_size, eps=1e-12)


class _BertLayer(nn.Module):
    def __init__(self, hidden_size: int = 768, num_heads: int = 12,
                 intermediate_size: int = 3072, dropout: float = 0.1):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.attention = _BertAttention(hidden_size, num_heads)
        self.intermediate = _BertIntermediate(hidden_size, intermediate_size)
        self.output = _BertOutput(intermediate_size, hidden_size)

    def execute(self, x: jt.Var, allowed: jt.Var) -> jt.Var:
        projections = getattr(self.attention, 'self')
        batch, length, _ = x.shape
        heads = projections.num_heads
        head_dim = projections.head_dim

        def project(layer):
            return layer(x).reshape(batch, length, heads, head_dim).permute(0, 2, 1, 3)

        scores = jt.matmul(
            project(projections.query),
            project(projections.key).permute(0, 1, 3, 2)) * (head_dim ** -0.5)
        weights = nn.softmax(jt.where(allowed[:, None], scores, -1e30), dim=-1)
        context = jt.matmul(self.dropout(weights), project(projections.value))
        context = context.permute(0, 2, 1, 3).reshape(batch, length, self.hidden_size)
        attn_out = self.attention.output
        x = attn_out.LayerNorm(x + self.dropout(attn_out.dense(context)))
        hidden = nn.gelu(self.intermediate.dense(x))
        return self.output.LayerNorm(x + self.dropout(self.output.dense(hidden)))


class _BertEmbeddings(nn.Module):
    def __init__(self, vocab_size: int, hidden_size: int, max_position_embeddings: int):
        super().__init__()
        self.word_embeddings = nn.Embedding(vocab_size, hidden_size)
        self.position_embeddings = nn.Embedding(max_position_embeddings, hidden_size)
        self.token_type_embeddings = nn.Embedding(2, hidden_size)
        self.LayerNorm = nn.LayerNorm(hidden_size, eps=1e-12)
        self.position_ids = jt.arange(max_position_embeddings).int64().reshape(1, max_position_embeddings).stop_grad()


class _BertEncoder(nn.Module):
    def __init__(self, num_layers: int, hidden_size: int, num_heads: int,
                 intermediate_size: int, dropout: float):
        super().__init__()
        self.layer = nn.ModuleList([
            _BertLayer(hidden_size, num_heads, intermediate_size, dropout)
            for _ in range(num_layers)
        ])


class _BertCore(nn.Module):
    def __init__(self, vocab_size: int, hidden_size: int, num_layers: int,
                 num_heads: int, intermediate_size: int, max_position_embeddings: int,
                 dropout: float):
        super().__init__()
        self.embeddings = _BertEmbeddings(vocab_size, hidden_size, max_position_embeddings)
        self.encoder = _BertEncoder(num_layers, hidden_size, num_heads, intermediate_size, dropout)


class _BertBody(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.language_dim = int(kwargs['hidden_size'])
        self.model = _BertCore(**kwargs)


class _LanguageBackbone(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.body = _BertBody(**kwargs)


class BertModel(nn.Module):
    """BERT language encoder matching ``models/language_models/bert.py`` state_dict layout."""

    def __init__(self,
                 name: str = 'bert-base-uncased',
                 vocab_path=None,
                 vocab_size: int = 30522,
                 hidden_size: int = 768,
                 num_hidden_layers: int = 12,
                 num_attention_heads: int = 12,
                 intermediate_size: int = 3072,
                 max_position_embeddings: int = 512,
                 dropout: float = 0.1,
                 **kwargs) -> None:
        super().__init__()
        self.name = name
        self.vocab_path = vocab_path
        self._resolved_vocab = None
        self.language_dim = int(hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.language_backbone = _LanguageBackbone(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            num_layers=num_hidden_layers,
            num_heads=num_attention_heads,
            intermediate_size=intermediate_size,
            max_position_embeddings=max_position_embeddings,
            dropout=dropout)

    def get_vocab_path(self) -> Path:
        if self._resolved_vocab is None:
            self._resolved_vocab = resolve_vocab(self.name, self.vocab_path)
        return self._resolved_vocab

    def encode_classes(self, class_names, max_tokens: int = 256):
        return encode_class_prompt(self.get_vocab_path(), class_names, max_tokens=max_tokens)

    def execute(self, tokens: jt.Var, positions: jt.Var, allowed: jt.Var) -> jt.Var:
        bert = self.language_backbone.body.model
        emb = bert.embeddings
        x = (emb.word_embeddings(tokens)
             + emb.token_type_embeddings.weight[0]
             + emb.position_embeddings(positions))
        x = self.dropout(emb.LayerNorm(x))
        for layer in bert.encoder.layer:
            x = layer(x, allowed)
        return x
