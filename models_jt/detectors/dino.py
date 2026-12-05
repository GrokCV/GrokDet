"""DINO detector in native Jittor matching ``models/detectors/dino.py``."""

import jittor as jt
from jittor import nn
from mmengine.structures import InstanceData

from backends.jittor_backend import JtBaseModel
from utils.builder import build_backbone, build_head, build_neck

from ..layers.transformer.dino_layers import (
    CdnQueryGenerator, DeformableDetrTransformerEncoder,
    DinoTransformerDecoder, init_transformer_weights, prepare_pyramid,
    select_proposals, top_detections)
from ..losses.dino_criterion import (DinoCriterion, Targets, batch_losses,
                                     decoder_losses)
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
        self.bbox_head = build_head(head_cfg)

        dn_kwargs = dict(dn_cfg or {})
        self.dn_query_generator = CdnQueryGenerator(
            num_classes=self.bbox_head.num_classes,
            embed_dims=self.embed_dims,
            **dn_kwargs)
        self.criterion = DinoCriterion(bbox_head, train_cfg, dn_cfg)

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

    def _decode_image(self, image: jt.Var, target=None, batch=None):
        features = self.extract_feat(image)
        num_feats = self.embed_dims // 2
        value, pos, shapes, refs, proposals, valid = prepare_pyramid(
            features, self.level_embed, num_feats=num_feats, temperature=self.temperature)
        memory = self.encoder(value, pos, shapes, refs)
        proposal_memory = jt.where(valid, memory, 0.0)
        proposal_memory = self.memory_trans_norm(self.memory_trans_fc(proposal_memory))
        logits = self.bbox_head.cls_branches[-1](proposal_memory)
        offsets = self.bbox_head.reg_branches[-1](proposal_memory)
        if target is not None:
            return decoder_losses(self, memory, shapes, logits, offsets + proposals, target, batch)
        boxes = select_proposals(logits, offsets + proposals, self.num_queries)
        query = self.query_embedding.weight[:boxes.shape[1]].unsqueeze(0)
        return self.decoder(query, memory, shapes, boxes, self.bbox_head)

    def forward(self, inputs: jt.Var, data_samples=None, mode: str = 'tensor'):
        if mode == 'tensor':
            return self._decode_image(inputs)
        if mode == 'loss':
            batch = self.criterion.batch_groups(data_samples)
            results = []
            for i, sample in enumerate(data_samples):
                h, w = sample.img_shape[:2]
                target = Targets.from_sample(sample)
                results.append(self._decode_image(inputs[i:i + 1, :, :h, :w], target, batch))
            return batch_losses(results, batch)
        if mode != 'predict':
            raise ValueError(f'Invalid DINO forward mode {mode!r}')
        for idx, sample in enumerate(data_samples):
            height, width = sample.img_shape[:2]
            logits, boxes = self._decode_image(inputs[idx:idx + 1, :, :height, :width])
            xyxy, scores, labels = top_detections(
                logits.sigmoid(), boxes, (height, width),
                sample.scale_factor, self.max_per_img)
            sample.pred_instances = InstanceData(
                bboxes=xyxy.numpy(),
                scores=scores.numpy(),
                labels=labels.numpy().astype('int64'))
        return data_samples
