"""Grounding DINO detector in native Jittor matching ``models/detectors/grounding_dino.py``."""

import jittor as jt
from jittor import nn

from utils.builder import build_language_model

from ..layers.transformer.dino_layers import prepare_pyramid, select_proposals
from ..layers.transformer.grounding_dino_layers import (
    GroundingDinoTransformerDecoder, GroundingDinoTransformerEncoder)
from ..losses.dino_criterion import Targets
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

    def _resolve_classes(self, sample):
        classes = sample.text
        if isinstance(classes, str):
            if not sample.get('custom_entities', False):
                raise ValueError('Use a class list or a period-separated custom-entities prompt')
            classes = [word.strip() for word in classes.split('.') if word.strip()]
        return tuple(classes)

    def _get_prompt(self, classes):
        if classes != self._classes:
            self._prompt = self.language_model.encode_classes(
                classes, max_tokens=self.bbox_head.max_text_len)
            self._classes = classes
        return self._prompt

    def _encode_prompt(self, prompt):
        if self._encoded_prompt is None or self._encoded_prompt[0] is not prompt:
            ids, positions, allowed, class_map = [jt.array(x) for x in prompt]
            with jt.no_grad():
                text = self.text_feat_map(self.language_model(ids, positions, allowed))
                text.sync()
            self._encoded_prompt = (prompt, text, positions, allowed, class_map)
        return self._encoded_prompt[1:]

    def forward(self, inputs: jt.Var, data_samples=None, mode: str = 'tensor'):
        if mode not in ('predict', 'tensor', 'loss'):
            raise ValueError(f'Invalid Grounding DINO forward mode {mode!r}')
        if data_samples is None or len(data_samples) != inputs.shape[0]:
            raise ValueError('Supply a data sample with text for each image')

        batch_size = inputs.shape[0]
        class_lists = [self._resolve_classes(s) for s in data_samples]
        shared_prompt = len(set(class_lists)) == 1

        # Extract multi-scale visual features once for the whole batch.
        feats = self.extract_feat(inputs)
        num_feats = self.embed_dims // 2
        vision, pos, shapes, refs, proposals, valid, valid_ratios, memory_mask = prepare_pyramid(
            feats,
            self.level_embed,
            num_feats=num_feats,
            temperature=self.temperature,
            data_samples=data_samples,
            input_shape=inputs.shape[-2:])

        if shared_prompt:
            prompt = self._get_prompt(class_lists[0])
            if mode == 'loss':
                self._encoded_prompt = None
                ids, positions, allowed = [jt.array(a) for a in prompt[:3]]
                text = self.text_feat_map(self.language_model(ids, positions, allowed))
                class_map = None
            else:
                text, positions, allowed, class_map = self._encode_prompt(prompt)

            if batch_size > 1:
                text = text.broadcast((batch_size, text.shape[1], text.shape[2]))
                positions = positions.broadcast((batch_size, positions.shape[1]))
                allowed = allowed.broadcast((batch_size, allowed.shape[1], allowed.shape[2]))

            memory, text = self.encoder(
                vision, pos, shapes, refs, text, positions, allowed,
                key_padding_mask=memory_mask)
            proposal_memory = jt.where(valid, memory, 0.0)
            proposal_memory = self.memory_trans_norm(self.memory_trans_fc(proposal_memory))
            enc_logits = self.bbox_head.cls_branches[-1](proposal_memory, text)
            enc_boxes = self.bbox_head.reg_branches[-1](proposal_memory) + proposals

            if mode == 'loss':
                batch = self.bbox_head.batch_groups(data_samples)
                results = []
                for i, sample in enumerate(data_samples):
                    target = Targets.from_sample(sample, prompt[3])
                    results.append(
                        self.bbox_head.loss_single(
                            self,
                            memory[i:i + 1],
                            shapes,
                            enc_logits[i:i + 1],
                            enc_boxes[i:i + 1],
                            target,
                            batch,
                            text=text[i:i + 1],
                            valid_ratios=valid_ratios[i:i + 1],
                            memory_mask=memory_mask[i:i + 1]))
                return self.bbox_head.reduce_batch_losses(results, batch)

            reference = select_proposals(enc_logits, enc_boxes, self.num_queries)
            query = self.query_embedding.weight[:reference.shape[1]].unsqueeze(0).broadcast(
                (batch_size, reference.shape[1], self.embed_dims))
            logits, boxes = self.decoder(
                query, memory, shapes, reference, text, self.bbox_head,
                valid_ratios=valid_ratios, memory_mask=memory_mask)
            scores = jt.matmul(logits.sigmoid(), class_map)
            if mode == 'tensor':
                return [(boxes[i], scores[i]) for i in range(batch_size)]
            for i, sample in enumerate(data_samples):
                sample.pred_instances = self.bbox_head.predict_single(
                    scores[i:i + 1], boxes[i:i + 1], sample, self.max_per_img)
            return data_samples

        # Per-sample prompts (different custom texts within the same batch).
        raw_outputs = []
        image_results = []
        batch = self.bbox_head.batch_groups(data_samples) if mode == 'loss' else None
        for i, (sample, classes) in enumerate(zip(data_samples, class_lists)):
            prompt = self._get_prompt(classes)
            if mode == 'loss':
                self._encoded_prompt = None
                ids, positions, allowed = [jt.array(a) for a in prompt[:3]]
                text = self.text_feat_map(self.language_model(ids, positions, allowed))
                class_map = None
            else:
                text, positions, allowed, class_map = self._encode_prompt(prompt)

            memory_i, text_i = self.encoder(
                vision[i:i + 1], pos[i:i + 1], shapes, refs[i:i + 1],
                text, positions, allowed, key_padding_mask=memory_mask[i:i + 1])
            proposal_mem = jt.where(valid[i:i + 1], memory_i, 0.0)
            proposal_mem = self.memory_trans_norm(self.memory_trans_fc(proposal_mem))
            enc_logits_i = self.bbox_head.cls_branches[-1](proposal_mem, text_i)
            enc_boxes_i = self.bbox_head.reg_branches[-1](proposal_mem) + proposals[i:i + 1]

            if mode == 'loss':
                target = Targets.from_sample(sample, prompt[3])
                image_results.append(
                    self.bbox_head.loss_single(
                        self, memory_i, shapes, enc_logits_i, enc_boxes_i,
                        target, batch, text=text_i,
                        valid_ratios=valid_ratios[i:i + 1],
                        memory_mask=memory_mask[i:i + 1]))
                continue

            reference_i = select_proposals(enc_logits_i, enc_boxes_i, self.num_queries)
            query_i = self.query_embedding.weight[:reference_i.shape[1]].unsqueeze(0)
            logits_i, boxes_i = self.decoder(
                query_i, memory_i, shapes, reference_i, text_i, self.bbox_head,
                valid_ratios=valid_ratios[i:i + 1], memory_mask=memory_mask[i:i + 1])
            scores_i = jt.matmul(logits_i.sigmoid(), class_map)
            if mode == 'tensor':
                raw_outputs.append((boxes_i[0], scores_i[0]))
                continue
            sample.pred_instances = self.bbox_head.predict_single(
                scores_i, boxes_i, sample, self.max_per_img)

        if mode == 'loss':
            return self.bbox_head.reduce_batch_losses(image_results, batch)
        return data_samples if mode == 'predict' else raw_outputs
