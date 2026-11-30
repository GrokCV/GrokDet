"""GrokDet training and prediction adapter for COCO Grounding DINO Swin-T."""
import os
from pathlib import Path

import jittor as jt
from mmengine.structures import InstanceData

from backends.jittor_backend import JtBaseModel
from ..dino_transformer import init_transformer_weights, top_detections
from ..dino_training import DinoCriterion, Targets, batch_losses
from ..grounding_dino import GroundingCore
from ..grounding_text import encode_class_prompt


def resolve_vocab(language_model, vocab_path):
    location = vocab_path or os.environ.get('GROKDET_BERT_VOCAB') or language_model['name']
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
        f'Cannot find BERT vocab.txt at {path}. Set model.language_model.name to the local '
        'bert-base-uncased directory or GROKDET_BERT_VOCAB to its vocab.txt.')


class GroundingDINO(GroundingCore, JtBaseModel):
    def __init__(self, backbone, neck, bbox_head, language_model, encoder, decoder,
                 positional_encoding, num_queries=900, with_box_refine=True,
                 as_two_stage=True, data_preprocessor=None, train_cfg=None, test_cfg=None,
                 init_cfg=None, dn_cfg=None, vocab_path=None):
        if (backbone.get('type') != 'SwinTransformer' or backbone.get('embed_dims') != 96
                or tuple(backbone.get('depths', ())) != (2, 2, 6, 2)
                or tuple(neck.get('in_channels', ())) != (192, 384, 768)
                or bbox_head.get('num_classes') != 80 or num_queries != 900
                or not as_two_stage or not with_box_refine
                or encoder['num_layers'] != 6 or decoder['num_layers'] != 6
                or positional_encoding['temperature'] != 20):
            raise ValueError('This Jittor implementation requires the Grounding DINO Swin-T COCO configuration')
        if isinstance(data_preprocessor, dict):
            data_preprocessor = data_preprocessor.copy()
            if data_preprocessor.pop('pad_mask', False):
                raise ValueError('COCO bbox inference requires pad_mask=False')
        super().__init__(data_preprocessor=data_preprocessor, init_cfg=init_cfg)
        self._vocab = resolve_vocab(language_model, vocab_path)
        self._classes = None
        self.max_per_img = int((test_cfg or {}).get('max_per_img', 300))
        self.criterion = DinoCriterion(bbox_head, train_cfg, dn_cfg)
        self._init_detector(backbone.get('drop_path_rate', .2))

    def init_weights(self):
        if self._is_init:
            return
        super().init_weights()
        init_transformer_weights(self)
        jt.init.xavier_uniform_(self.text_feat_map.weight)
        jt.init.constant_(self.text_feat_map.bias, 0.)

    def forward(self, inputs, data_samples=None, mode='tensor'):
        if mode not in ('predict', 'tensor', 'loss'):
            raise ValueError(f'Invalid Grounding DINO forward mode {mode!r}')
        if data_samples is None or len(data_samples) != inputs.shape[0]:
            raise ValueError('Supply a data sample with text for each image')
        raw_outputs = []
        image_results = []
        if mode == 'loss':
            batch = self.criterion.batch_groups(data_samples)
        for i, sample in enumerate(data_samples):
            classes = sample.text
            if isinstance(classes, str):
                if not sample.get('custom_entities', False):
                    raise ValueError('Use the COCO class list or a period-separated custom-entities prompt')
                classes = [word.strip() for word in classes.split('.') if word.strip()]
            classes = tuple(classes)
            if classes != self._classes:
                self._prompt = encode_class_prompt(self._vocab, classes)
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
            xyxy, scores, labels = top_detections(scores.unsqueeze(0), boxes.unsqueeze(0),
                                                  (height, width), sample.scale_factor, self.max_per_img)
            sample.pred_instances = InstanceData(bboxes=xyxy.numpy(), scores=scores.numpy(),
                                                 labels=labels.numpy().astype('int64'))
        if mode == 'loss':
            return batch_losses(image_results, batch)
        return data_samples if mode == 'predict' else raw_outputs
