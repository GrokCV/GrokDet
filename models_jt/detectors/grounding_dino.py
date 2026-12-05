"""Grounding DINO detector in native Jittor matching ``models/detectors/grounding_dino.py``."""

import jittor as jt
from jittor import nn
from mmengine.structures import InstanceData

from utils.builder import build_language_model

from ..layers.transformer.dino_layers import (prepare_pyramid, select_proposals,
                                              top_detections)
from ..layers.transformer.grounding_dino_layers import (
    GroundingDinoTransformerDecoder, GroundingDinoTransformerEncoder)
from ..losses.dino_criterion import Targets, batch_losses, decoder_losses
from .dino import DINO


class GroundingDINO(DINO):
    """Open-set Grounding DINO inheriting from ``DINO`` as in the PyTorch backend."""

    def __init__(self,
                 language_model,
                 *args,
                 vocab_path=None,
                 **kwargs) -> None:
        self.language_model_cfg = dict(language_model)
        if vocab_path is not None:
            self.language_model_cfg['vocab_path'] = vocab_path
        self._classes = None
        self._prompt = None
        self._encoded_prompt = None
        super().__init__(*args, **kwargs)

    def _init_layers(self) -> None:
        self.encoder = GroundingDinoTransformerEncoder(**self.encoder_cfg)
        self.decoder = GroundingDinoTransformerDecoder(**self.decoder_cfg)
        self.embed_dims = self.encoder.embed_dims
        self.query_embedding = nn.Embedding(self.num_queries, self.embed_dims)
        self.level_embed = jt.zeros((self.num_feature_levels, self.embed_dims))
        self.memory_trans_fc = nn.Linear(self.embed_dims, self.embed_dims)
        self.memory_trans_norm = nn.LayerNorm(self.embed_dims)
        self.language_model = build_language_model(self.language_model_cfg)
        self.text_feat_map = nn.Linear(self.language_model.language_dim, self.embed_dims)

    def init_weights(self) -> None:
        if self._is_init:
            return
        super().init_weights()
        jt.init.xavier_uniform_(self.text_feat_map.weight)
        jt.init.constant_(self.text_feat_map.bias, 0.0)

    def load_parameters(self, params):
        self._encoded_prompt = None
        return super().load_parameters(params)

    def train(self):
        self._encoded_prompt = None
        return super().train()

    def eval(self):
        self._encoded_prompt = None
        return super().eval()

    def _encode_prompt(self, prompt):
        if self._encoded_prompt is None or self._encoded_prompt[0] is not prompt:
            ids, positions, allowed, class_map = [jt.array(x) for x in prompt]
            with jt.no_grad():
                text = self.text_feat_map(self.language_model(ids, positions, allowed))
                text.sync()
            self._encoded_prompt = (prompt, text, positions, allowed, class_map)
        return self._encoded_prompt[1:]

    def _decode_image(self, image: jt.Var, prompt, target=None, batch=None):
        if target is not None:
            self._encoded_prompt = None
            ids, positions, allowed = [jt.array(a) for a in prompt[:3]]
            text = self.text_feat_map(self.language_model(ids, positions, allowed))
        else:
            text, positions, allowed, class_map = self._encode_prompt(prompt)

        feats = self.extract_feat(image)
        num_feats = self.embed_dims // 2
        vision, pos, shapes, refs, proposals, valid = prepare_pyramid(
            feats, self.level_embed, num_feats=num_feats, temperature=self.temperature)
        memory, text = self.encoder(vision, pos, shapes, refs, text, positions, allowed)
        proposal_memory = jt.where(valid, memory, 0.0)
        proposal_memory = self.memory_trans_norm(self.memory_trans_fc(proposal_memory))
        enc_logits = self.bbox_head.cls_branches[-1](proposal_memory, text)
        enc_boxes = self.bbox_head.reg_branches[-1](proposal_memory) + proposals
        if target is not None:
            return decoder_losses(self, memory, shapes, enc_logits, enc_boxes, target, batch, text)

        reference = select_proposals(enc_logits, enc_boxes, self.num_queries)
        query = self.query_embedding.weight[:reference.shape[1]].unsqueeze(0)
        logits, boxes = self.decoder(query, memory, shapes, reference, text, self.bbox_head)
        scores = jt.matmul(logits.sigmoid(), class_map)
        return boxes[0], scores[0]

    def forward(self, inputs: jt.Var, data_samples=None, mode: str = 'tensor'):
        if mode not in ('predict', 'tensor', 'loss'):
            raise ValueError(f'Invalid Grounding DINO forward mode {mode!r}')
        if data_samples is None or len(data_samples) != inputs.shape[0]:
            raise ValueError('Supply a data sample with text for each image')

        raw_outputs = []
        image_results = []
        batch = self.criterion.batch_groups(data_samples) if mode == 'loss' else None

        for i, sample in enumerate(data_samples):
            classes = sample.text
            if isinstance(classes, str):
                if not sample.get('custom_entities', False):
                    raise ValueError('Use a class list or a period-separated custom-entities prompt')
                classes = [word.strip() for word in classes.split('.') if word.strip()]
            classes = tuple(classes)
            if classes != self._classes:
                self._prompt = self.language_model.encode_classes(
                    classes, max_tokens=self.bbox_head.max_text_len)
                self._classes = classes
            height, width = sample.img_shape[:2]
            image = inputs[i:i + 1, :, :height, :width]
            if mode == 'loss':
                target = Targets.from_sample(sample, self._prompt[3])
                image_results.append(self._decode_image(image, self._prompt, target, batch))
                continue
            boxes, scores = self._decode_image(image, self._prompt)
            if mode == 'tensor':
                raw_outputs.append((boxes, scores))
                continue
            xyxy, scores, labels = top_detections(
                scores.unsqueeze(0), boxes.unsqueeze(0),
                (height, width), sample.scale_factor, self.max_per_img)
            sample.pred_instances = InstanceData(
                bboxes=xyxy.numpy(),
                scores=scores.numpy(),
                labels=labels.numpy().astype('int64'))

        if mode == 'loss':
            return batch_losses(image_results, batch)
        return data_samples if mode == 'predict' else raw_outputs
