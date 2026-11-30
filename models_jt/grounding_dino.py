"""Native Jittor transformer for the COCO-finetuned Swin-T Grounding DINO."""
import math

import jittor as jt
from jittor import nn

from .backbones.grounding_swin import SwinTiny
from .dino_training import decoder_losses
from .dino_transformer import (ChannelMapper, DeformAttention, EncoderLayer, FFN, RefPointHead,
                               RegressionHead, SelfAttention, coordinate_encoding, inverse_sigmoid,
                               prepare_pyramid, select_proposals, top_detections)
from .grounding_text import GroundingBert, encode_class_prompt


class FusionAttention(nn.Module):
    def __init__(self):
        self.dropout = nn.Dropout(.1)
        self.v_proj = nn.Linear(256, 1024)
        self.l_proj = nn.Linear(256, 1024)
        self.values_v_proj = nn.Linear(256, 1024)
        self.values_l_proj = nn.Linear(256, 1024)
        self.out_v_proj = nn.Linear(1024, 256)
        self.out_l_proj = nn.Linear(1024, 256)

    def execute(self, vision, text):
        def split(x):
            return x.reshape(x.shape[0], x.shape[1], 4, 256).permute(0, 2, 1, 3)

        def attend(scores, values, projection):
            context = jt.matmul(self.dropout(nn.softmax(scores, dim=-1)), split(values)).permute(0, 2, 1, 3)
            return projection(context.reshape(context.shape[0], context.shape[1], 1024))

        q = split(self.v_proj(vision)) / 16.
        k = split(self.l_proj(text))
        scores = jt.matmul(q, k.permute(0, 1, 3, 2)).clamp(-50000., 50000.)
        reverse = scores.permute(0, 1, 3, 2)
        reverse = (reverse - reverse.max(-1, keepdims=True)).clamp(-50000., 50000.)
        return (attend(scores, self.values_l_proj(text), self.out_v_proj),
                attend(reverse, self.values_v_proj(vision), self.out_l_proj))


class FusionLayer(nn.Module):
    def __init__(self):
        self.layer_norm_v = nn.LayerNorm(256)
        self.layer_norm_l = nn.LayerNorm(256)
        self.gamma_v = jt.full((256,), 1e-4)
        self.gamma_l = jt.full((256,), 1e-4)
        self.attn = FusionAttention()

    def execute(self, vision, text):
        vision, text = self.layer_norm_v(vision), self.layer_norm_l(text)
        dv, dl = self.attn(vision, text)
        return vision + dv * self.gamma_v, text + dl * self.gamma_l


class TextEncoderLayer(nn.Module):
    def __init__(self):
        self.self_attn = SelfAttention(4)
        self.ffn = FFN(1024)
        self.norms = nn.ModuleList([nn.LayerNorm(256) for _ in range(2)])

    def execute(self, text, position, allowed):
        q = text + position
        x = self.norms[0](text + self.self_attn(q, q, text, mask=allowed == 0))
        return self.norms[1](self.ffn(x))


class GroundingEncoder(nn.Module):
    def __init__(self):
        self.layers = nn.ModuleList([EncoderLayer() for _ in range(6)])
        self.text_layers = nn.ModuleList([TextEncoderLayer() for _ in range(6)])
        self.fusion_layers = nn.ModuleList([FusionLayer() for _ in range(6)])

    def execute(self, vision, position, shapes, references, text, position_ids, allowed):
        freq = 10000 ** (jt.arange(128).float32() / 128.)
        phase = position_ids.float32().unsqueeze(-1) * (2. * math.pi) / freq
        text_pos = jt.stack((phase.sin(), phase.cos()), dim=-1).reshape(1, -1, 256)
        for i, layer in enumerate(self.layers):
            vision, text = self.fusion_layers[i](vision, text)
            text = self.text_layers[i](text, text_pos, allowed)
            vision = layer(vision, position, shapes, references)
        return vision, text


class GroundingDecoderLayer(nn.Module):
    def __init__(self):
        self.self_attn = SelfAttention()
        self.cross_attn_text = SelfAttention()
        self.cross_attn = DeformAttention()
        self.ffn = FFN()
        self.norms = nn.ModuleList([nn.LayerNorm(256) for _ in range(4)])

    def execute(self, query, pos, memory, shapes, reference, text, mask=None):
        q = query + pos
        x = self.norms[0](query + self.self_attn(q, q, query, mask=mask))
        x = self.norms[1](x + self.cross_attn_text(x + pos, text, text))
        x = self.norms[2](x + self.cross_attn(x + pos, memory, shapes, reference.unsqueeze(2)))
        return self.norms[3](self.ffn(x))


class ContrastiveHead(nn.Module):
    def __init__(self):
        self.log_scale = jt.zeros(1)

    def execute(self, features, text):
        return jt.matmul(features, text.permute(0, 2, 1)) * self.log_scale.exp()


class GroundingCore:
    """Shared Swin-T COCO checkpoint architecture."""

    def _init_detector(self, drop_path_rate=.2):
        self._encoded_prompt = None
        self.backbone = SwinTiny(drop_path_rate)
        self.language_model = GroundingBert()
        self.text_feat_map = nn.Linear(768, 256)
        self.neck = ChannelMapper([192, 384, 768], bias=True)
        self.encoder = GroundingEncoder()
        self.decoder = nn.Module()
        self.decoder.layers = nn.ModuleList([GroundingDecoderLayer() for _ in range(6)])
        self.decoder.ref_point_head = RefPointHead()
        self.decoder.norm = nn.LayerNorm(256)
        self.level_embed = jt.zeros((4, 256))
        self.memory_trans_fc = nn.Linear(256, 256)
        self.memory_trans_norm = nn.LayerNorm(256)
        self.query_embedding = nn.Embedding(900, 256)
        self.bbox_head = nn.Module()
        self.bbox_head.cls_branches = nn.ModuleList([ContrastiveHead() for _ in range(7)])
        self.bbox_head.reg_branches = nn.ModuleList([RegressionHead() for _ in range(7)])
        self.dn_query_generator = nn.Module()
        self.dn_query_generator.label_embedding = nn.Embedding(80, 256)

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

    def _decode_image(self, image, prompt, target=None, batch=None):
        if target is not None:
            self._encoded_prompt = None
            ids, positions, allowed = [jt.array(a) for a in prompt[:3]]
            text = self.text_feat_map(self.language_model(ids, positions, allowed))
        else:
            text, positions, allowed, class_map = self._encode_prompt(prompt)
        feats = self.neck(self.backbone(image))
        vision, pos, shapes, refs, proposals, valid = prepare_pyramid(feats, self.level_embed)
        memory, text = self.encoder(vision, pos, shapes, refs, text, positions, allowed)
        proposal_memory = jt.where(valid, memory, 0.)
        proposal_memory = self.memory_trans_norm(self.memory_trans_fc(proposal_memory))
        cls = self.bbox_head.cls_branches
        reg = self.bbox_head.reg_branches
        enc_logits = cls[6](proposal_memory, text)
        enc_boxes = reg[6](proposal_memory) + proposals
        if target is not None:
            return decoder_losses(self, memory, shapes, enc_logits, enc_boxes, target, batch, text)
        reference = select_proposals(enc_logits, enc_boxes)
        query = self.query_embedding.weight.unsqueeze(0)[:, :reference.shape[1]]
        for i, layer in enumerate(self.decoder.layers):
            query_pos = self.decoder.ref_point_head(coordinate_encoding(reference))
            query = layer(query, query_pos, memory, shapes, reference, text)
            if i < 5:
                reference = (reg[i](query) + inverse_sigmoid(reference, eps=1e-3)).sigmoid()
        hidden = self.decoder.norm(query)
        boxes = (reg[5](hidden) + inverse_sigmoid(reference)).sigmoid()
        scores = jt.matmul(cls[5](hidden, text).sigmoid(), class_map)
        return boxes[0], scores[0]


class GroundingDINO(GroundingCore, nn.Module):
    def __init__(self, vocab_path, class_names):
        self._prompt = encode_class_prompt(vocab_path, class_names)
        self._init_detector()
        self.eval()

    def execute(self, image):
        """Return [Q,4] normalized cxcywh and [Q,C] COCO class probabilities."""
        return self._decode_image(image, self._prompt)

    def predict(self, image, image_shape, scale_factor):
        boxes, scores = self(image)
        return top_detections(scores.unsqueeze(0), boxes.unsqueeze(0), image_shape, scale_factor)
