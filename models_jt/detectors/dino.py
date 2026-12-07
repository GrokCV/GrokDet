"""DINO detector in native Jittor matching ``models/detectors/dino.py``."""

import jittor as jt
from jittor import nn

from backends.jittor_backend import JtBaseModel
from utils.builder import build_backbone, build_head, build_neck

from ..layers.transformer.dino_layers import (
    CdnQueryGenerator, DeformableDetrTransformerEncoder,
    DinoTransformerDecoder, init_transformer_weights, prepare_pyramid,
    select_proposals)
from ..losses.dino_criterion import Targets
from ..ops.boxes import cfg_get


class DINO(JtBaseModel):
    """DINO detector built through GrokDet's explicit component catalogs."""

    def __init__(self,
                 backbone,
                 neck,
                 encoder,
                 decoder,
                 bbox_head,
                 positional_encoding=None,
                 num_queries: int = 900,
                 with_box_refine: bool = True,
                 as_two_stage: bool = True,
                 train_cfg=None,
                 test_cfg=None,
                 data_preprocessor=None,
                 init_cfg=None,
                 dn_cfg=None,
                 **kwargs) -> None:
        if not as_two_stage or not with_box_refine:
            raise ValueError('DINO requires as_two_stage=True and with_box_refine=True')
        super().__init__(data_preprocessor=data_preprocessor, init_cfg=init_cfg)

        self.encoder_cfg = dict(encoder)
        self.decoder_cfg = dict(decoder)
        self.positional_encoding_cfg = dict(positional_encoding or {})
        self.temperature = float(self.positional_encoding_cfg.get('temperature', 20.0))
        self.num_queries = int(num_queries)
        self.max_per_img = int(cfg_get(test_cfg, 'max_per_img', 300))
        self.train_cfg = train_cfg
        self.test_cfg = test_cfg

        self.backbone = build_backbone(backbone)
        self.neck = build_neck(neck)
        self.num_feature_levels = int(
            neck.get('num_outs', len(neck['in_channels']))
            if isinstance(neck, dict) else self.neck.num_outs)

        self._init_layers()

        head_cfg = dict(bbox_head)
        head_cfg.setdefault('embed_dims', self.embed_dims)
        head_cfg.setdefault('num_pred_layer', len(self.decoder.layers) + 1)
        head_cfg.setdefault('train_cfg', train_cfg)
        head_cfg.setdefault('dn_cfg', dn_cfg)
        self.bbox_head = build_head(head_cfg)

        dn_kwargs = dict(dn_cfg or {})
        self.dn_query_generator = CdnQueryGenerator(
            num_classes=self.bbox_head.num_classes,
            embed_dims=self.embed_dims,
            **dn_kwargs)

    def _init_layers(self) -> None:
        self.encoder = DeformableDetrTransformerEncoder(**self.encoder_cfg)
        self.decoder = DinoTransformerDecoder(**self.decoder_cfg)
        self.embed_dims = self.encoder.embed_dims
        self.query_embedding = nn.Embedding(self.num_queries, self.embed_dims)
        self.level_embed = jt.zeros((self.num_feature_levels, self.embed_dims))
        self.memory_trans_fc = nn.Linear(self.embed_dims, self.embed_dims)
        self.memory_trans_norm = nn.LayerNorm(self.embed_dims)

    def init_weights(self) -> None:
        if self._is_init:
            return
        super().init_weights()
        init_transformer_weights(self)

    def extract_feat(self, inputs: jt.Var):
        return self.neck(self.backbone(inputs))

    def _encode_batch(self, inputs: jt.Var, data_samples=None):
        features = self.extract_feat(inputs)
        num_feats = self.embed_dims // 2
        value, pos, shapes, refs, proposals, valid, valid_ratios, memory_mask = prepare_pyramid(
            features,
            self.level_embed,
            num_feats=num_feats,
            temperature=self.temperature,
            data_samples=data_samples,
            input_shape=inputs.shape[-2:])
        memory = self.encoder(value, pos, shapes, refs, key_padding_mask=memory_mask)
        proposal_memory = jt.where(valid, memory, 0.0)
        proposal_memory = self.memory_trans_norm(self.memory_trans_fc(proposal_memory))
        logits = self.bbox_head.cls_branches[-1](proposal_memory)
        offsets = self.bbox_head.reg_branches[-1](proposal_memory)
        return memory, shapes, logits, offsets + proposals, valid_ratios, memory_mask

    def forward(self, inputs: jt.Var, data_samples=None, mode: str = 'tensor'):
        if mode not in ('tensor', 'predict', 'loss'):
            raise ValueError(f'Invalid DINO forward mode {mode!r}')

        memory, shapes, enc_logits, enc_boxes, valid_ratios, memory_mask = self._encode_batch(
            inputs, data_samples if mode != 'tensor' else None)

        if mode == 'loss':
            batch = self.bbox_head.batch_groups(data_samples)
            results = []
            for i, sample in enumerate(data_samples):
                target = Targets.from_sample(sample)
                results.append(
                    self.bbox_head.loss_single(
                        self,
                        memory[i:i + 1],
                        shapes,
                        enc_logits[i:i + 1],
                        enc_boxes[i:i + 1],
                        target,
                        batch,
                        valid_ratios=valid_ratios[i:i + 1],
                        memory_mask=memory_mask[i:i + 1]))
            return self.bbox_head.reduce_batch_losses(results, batch)

        boxes = select_proposals(enc_logits, enc_boxes, self.num_queries)
        batch_size = inputs.shape[0]
        query = self.query_embedding.weight[:boxes.shape[1]].unsqueeze(0).broadcast(
            (batch_size, boxes.shape[1], self.embed_dims))
        logits, pred_boxes = self.decoder(
            query, memory, shapes, boxes, self.bbox_head,
            valid_ratios=valid_ratios, memory_mask=memory_mask)

        if mode == 'tensor':
            return logits, pred_boxes

        probs = logits.sigmoid()
        for idx, sample in enumerate(data_samples):
            sample.pred_instances = self.bbox_head.predict_single(
                probs[idx:idx + 1], pred_boxes[idx:idx + 1], sample, self.max_per_img)
        return data_samples
