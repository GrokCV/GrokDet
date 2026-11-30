"""Four-scale ResNet-50 DINO training and inference."""
import jittor as jt
from jittor import nn
from mmengine.structures import InstanceData

from backends.jittor_backend import JtBaseModel
from ..backbones.resnet import ResNet
from ..dino_training import DinoCriterion, Targets, batch_losses, decoder_losses
from ..dino_transformer import (ChannelMapper, DeformAttention, EncoderLayer, FFN,
                                RefPointHead, RegressionHead, SelfAttention,
                                coordinate_encoding, inverse_sigmoid, prepare_pyramid,
                                init_transformer_weights, select_proposals, top_detections)


class Encoder(nn.Module):
    def __init__(self, depth):
        self.layers = nn.ModuleList([EncoderLayer() for _ in range(depth)])

    def execute(self, x, position, shapes, references):
        for layer in self.layers:
            x = layer(x, position, shapes, references)
        return x


class DecoderLayer(nn.Module):
    def __init__(self):
        self.self_attn = SelfAttention()
        self.cross_attn = DeformAttention()
        self.ffn = FFN()
        self.norms = nn.ModuleList([nn.LayerNorm(256) for _ in range(3)])

    def execute(self, x, pos, memory, shapes, refs, mask=None):
        q = x + pos
        x = self.norms[0](x + self.self_attn(q, q, x, mask=mask))
        x = self.norms[1](x + self.cross_attn(x + pos, memory, shapes, refs))
        return self.norms[2](self.ffn(x))


class Decoder(nn.Module):
    def __init__(self, depth):
        self.layers = nn.ModuleList([DecoderLayer() for _ in range(depth)])
        self.ref_point_head = RefPointHead()
        self.norm = nn.LayerNorm(256)

    def execute(self, query, memory, shapes, boxes, bbox_head):
        for i, layer in enumerate(self.layers):
            pos = self.ref_point_head(coordinate_encoding(boxes))
            query = layer(query, pos, memory, shapes, boxes.unsqueeze(2))
            if i + 1 < len(self.layers):
                delta = bbox_head.reg_branches[i](query)
                boxes = (delta + inverse_sigmoid(boxes, eps=1e-3)).sigmoid()
        # The official head applies the final regression to the normalized
        # query and the reference that entered the final decoder layer.
        hidden = self.norm(query)
        logits = bbox_head.cls_branches[i](hidden)
        boxes = (bbox_head.reg_branches[i](hidden) + inverse_sigmoid(boxes)).sigmoid()
        return logits, boxes


class DINOHead(nn.Module):
    def __init__(self, depth, classes):
        self.cls_branches = nn.ModuleList([nn.Linear(256, classes) for _ in range(depth + 1)])
        self.reg_branches = nn.ModuleList([RegressionHead() for _ in range(depth + 1)])


class DINO(JtBaseModel):
    def __init__(self, backbone, neck, encoder, decoder, bbox_head, num_queries=900,
                 test_cfg=None, data_preprocessor=None, init_cfg=None,
                 train_cfg=None, dn_cfg=None, **kwargs):
        super().__init__(data_preprocessor=data_preprocessor, init_cfg=init_cfg)
        if (backbone['type'] != 'ResNet' or backbone['depth'] != 50
                or list(neck['in_channels']) != [512, 1024, 2048]
                or neck['num_outs'] != 4):
            raise ValueError('The Jittor DINO implementation supports the four-scale R50 config')
        self.backbone = ResNet(**{k: v for k, v in backbone.items() if k != 'type'})
        self.neck = ChannelMapper(neck['in_channels'])
        self.encoder = Encoder(encoder['num_layers'])
        depth = decoder['num_layers']
        self.decoder = Decoder(depth)
        self.bbox_head = DINOHead(depth, bbox_head['num_classes'])
        self.criterion = DinoCriterion(bbox_head, train_cfg, dn_cfg)
        self.dn_query_generator = nn.Module()
        self.dn_query_generator.label_embedding = nn.Embedding(bbox_head['num_classes'], 256)
        self.num_queries = num_queries
        self.max_per_img = (test_cfg or {}).get('max_per_img', 300)
        self.query_embedding = nn.Embedding(num_queries, 256)
        self.level_embed = jt.zeros((4, 256))
        self.memory_trans_fc = nn.Linear(256, 256)
        self.memory_trans_norm = nn.LayerNorm(256)

    def init_weights(self):
        if self._is_init:
            return
        super().init_weights()
        init_transformer_weights(self)
        for classifier in self.bbox_head.cls_branches:
            jt.init.constant_(classifier.bias, -4.59511985013459)  # sigmoid prior = .01

    def _decode_image(self, image, target=None, batch=None):
        features = self.neck(self.backbone(image))
        value, pos, shapes, refs, proposals, valid = prepare_pyramid(features, self.level_embed)
        memory = self.encoder(value, pos, shapes, refs)
        proposal_memory = jt.where(valid, memory, 0.)
        proposal_memory = self.memory_trans_norm(self.memory_trans_fc(proposal_memory))
        logits = self.bbox_head.cls_branches[-1](proposal_memory)
        offsets = self.bbox_head.reg_branches[-1](proposal_memory)
        if target is not None:
            return decoder_losses(self, memory, shapes, logits, offsets + proposals, target, batch)
        boxes = select_proposals(logits, offsets + proposals, self.num_queries)
        query = self.query_embedding.weight[:boxes.shape[1]].unsqueeze(0)
        return self.decoder(query, memory, shapes, boxes, self.bbox_head)

    def forward(self, inputs, data_samples=None, mode='tensor'):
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
            xyxy, scores, labels = top_detections(logits.sigmoid(), boxes, (height, width),
                                                  sample.scale_factor, self.max_per_img)
            sample.pred_instances = InstanceData(bboxes=xyxy.numpy(), scores=scores.numpy(),
                                                 labels=labels.numpy().astype('int64'))
        return data_samples
