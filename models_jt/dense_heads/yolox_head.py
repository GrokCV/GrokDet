# Copyright (c) OpenMMLab. All rights reserved.
"""YOLOX decoupled head, SimOTA losses and native Jittor postprocessing."""
import math
import jittor as jt
from jittor import nn
import numpy as np
from mmengine.structures import InstanceData
from utils.builder import build_loss, build_taskutils
from ..layers.conv_module import ConvModule, DepthwiseSeparableConvModule
from ..ops import batched_nms
from ..ops.boxes import as_numpy, cfg_get, to_indices


class YOLOXHead(nn.Module):

    def __init__(self,
                 num_classes,
                 in_channels,
                 feat_channels=256,
                 stacked_convs=2,
                 strides=(8, 16, 32),
                 use_depthwise=False,
                 dcn_on_last_conv=False,
                 conv_bias='auto',
                 conv_cfg=None,
                 norm_cfg=dict(type='BN', momentum=0.03, eps=0.001),
                 act_cfg=dict(type='Swish'),
                 loss_cls=None,
                 loss_bbox=None,
                 loss_obj=None,
                 loss_l1=None,
                 train_cfg=None,
                 test_cfg=None,
                 init_cfg=None):
        super().__init__()
        if dcn_on_last_conv:
            raise NotImplementedError(
                'YOLOX Jittor head does not support DCNv2')
        self.num_classes, self.strides = int(num_classes), tuple(strides)
        self.train_cfg, self.test_cfg = train_cfg, test_cfg
        self.use_l1 = False
        binary = dict(type='CrossEntropyLoss',
                      use_sigmoid=True,
                      reduction='sum')
        self.loss_cls = build_loss(loss_cls or binary)
        self.loss_obj = build_loss(loss_obj or binary)
        self.loss_bbox = build_loss(loss_bbox or dict(type='IoULoss',
                                                      mode='square',
                                                      eps=1e-16,
                                                      reduction='sum',
                                                      loss_weight=5.))
        self.loss_l1 = build_loss(loss_l1
                                  or dict(type='L1Loss', reduction='sum'))
        self.multi_level_cls_convs = nn.ModuleList()
        self.multi_level_reg_convs = nn.ModuleList()
        self.multi_level_conv_cls = nn.ModuleList()
        self.multi_level_conv_reg = nn.ModuleList()
        self.multi_level_conv_obj = nn.ModuleList()
        conv = DepthwiseSeparableConvModule if use_depthwise else ConvModule

        def tower():
            return nn.Sequential(*[
                conv(in_channels if i == 0 else feat_channels,
                     feat_channels,
                     3,
                     padding=1,
                     bias=conv_bias,
                     conv_cfg=conv_cfg,
                     norm_cfg=norm_cfg,
                     act_cfg=act_cfg) for i in range(stacked_convs)
            ])

        for _ in strides:
            self.multi_level_cls_convs.append(tower())
            self.multi_level_reg_convs.append(tower())
            self.multi_level_conv_cls.append(
                nn.Conv2d(feat_channels, self.num_classes, 1))
            self.multi_level_conv_reg.append(nn.Conv2d(feat_channels, 4, 1))
            self.multi_level_conv_obj.append(nn.Conv2d(feat_channels, 1, 1))

    def init_weights(self):
        bias = -math.log((1 - .01) / .01)
        for cls, obj in zip(self.multi_level_conv_cls,
                            self.multi_level_conv_obj):
            jt.init.constant_(cls.bias, bias)
            jt.init.constant_(obj.bias, bias)

    def execute(self, features):
        classes, boxes, objects = [], [], []
        for i, x in enumerate(features):
            cls = self.multi_level_cls_convs[i](x)
            reg = self.multi_level_reg_convs[i](x)
            classes.append(self.multi_level_conv_cls[i](cls))
            boxes.append(self.multi_level_conv_reg[i](reg))
            objects.append(self.multi_level_conv_obj[i](reg))
        return classes, boxes, objects

    def flatten(self, levels):
        classes, boxes, objects = levels
        batch = classes[0].shape[0]
        priors = []
        for feature, stride in zip(classes, self.strides):
            sy, sx = (stride,
                      stride) if isinstance(stride, int) else (stride[1],
                                                               stride[0])
            yy, xx = np.indices(feature.shape[-2:], dtype=np.float32)
            priors.append(
                np.stack((xx.ravel() * sx, yy.ravel() * sy, np.full(
                    xx.size, sx), np.full(xx.size, sy)), 1).astype(np.float32))
        flatten = lambda values, channels: jt.concat([
            x.permute(0, 2, 3, 1).reshape(batch, -1, channels).float32()
            for x in values
        ],
                                                     dim=1)
        return flatten(classes, self.num_classes), flatten(boxes, 4), flatten(
            objects, 1), np.concatenate(priors)

    @staticmethod
    def decode(priors, deltas):
        priors = jt.array(priors).stop_grad()
        centers = deltas[..., :2] * priors[:, 2:] + priors[:, :2]
        half = deltas[..., 2:].exp() * priors[:, 2:] * .5
        return jt.concat((centers - half, centers + half), dim=-1)

    def predict(self, levels, samples, cfg=None):
        cfg = cfg or self.test_cfg or {}
        cls, deltas, obj, priors = self.flatten(levels)
        boxes = self.decode(priors, deltas)
        probabilities = cls.sigmoid()
        for i, sample in enumerate(samples):
            labels, scores = jt.argmax(probabilities[i], dim=1)
            scores = scores * obj[i, :, 0].sigmoid()
            selected = jt.where(scores >= cfg_get(cfg, 'score_thr', .01))[0]
            b, s, l = boxes[i, selected], scores[selected], labels[selected]
            # Rescaling before NMS matches BaseDenseHead._bbox_post_process.
            scale = np.asarray(sample.get('scale_factor', (1., 1.)),
                               np.float32)
            if scale.size == 2:
                scale = np.tile(scale, 2)
            b = b / jt.array(scale)
            minimum = cfg_get(cfg, 'min_bbox_size', -1)
            if minimum >= 0:
                valid = jt.where(((b[:, 2:] - b[:, :2]) > minimum).all(1))[0]
                b, s, l = b[valid], s[valid], l[valid]
            keep = batched_nms(b,
                               s,
                               l,
                               cfg_get(cfg_get(cfg, 'nms', {}),
                                       'iou_threshold', .65),
                               max_num=cfg_get(cfg, 'max_per_img', -1))
            sample.pred_instances = InstanceData(
                bboxes=b[keep].stop_grad(),
                scores=s[keep].stop_grad(),
                labels=l[keep].int64().stop_grad())
        return samples

    def loss(self, levels, samples, train_cfg=None):
        train_cfg = train_cfg or self.train_cfg
        if not train_cfg:
            raise ValueError('YOLOX training requires train_cfg.assigner')
        assigner = build_taskutils(train_cfg['assigner'])
        cls, deltas, obj, priors = self.flatten(levels)
        boxes = self.decode(priors, deltas)
        offsets = priors.copy()
        offsets[:, :2] += offsets[:, 2:] * .5
        # Assignment is nondifferentiable; keep targets detached from the graph.
        probabilities = (cls.sigmoid() * obj.sigmoid()).sqrt().numpy()
        decoded = boxes.numpy()
        cls_targets, box_targets, l1_targets, positive = [], [], [], []
        object_targets = np.zeros(obj.shape, np.float32)
        for i, sample in enumerate(samples):
            gt = sample.gt_instances
            assigned = assigner.assign(
                InstanceData(bboxes=decoded[i],
                             scores=probabilities[i],
                             priors=offsets), gt,
                sample.get('ignored_instances'))
            selected = np.flatnonzero(assigned.gt_inds > 0)
            target_ids = assigned.gt_inds[selected] - 1
            labels = as_numpy(gt.labels).astype(np.int32)[target_ids]
            targets = as_numpy(gt.bboxes).astype(np.float32)[target_ids]
            positive.append(selected + i * len(priors))
            object_targets[i, selected, 0] = 1.
            cls_targets.append(
                np.eye(self.num_classes, dtype=np.float32)[labels] *
                assigned.max_overlaps[selected, None])
            box_targets.append(targets)
            if self.use_l1:
                centers = (targets[:, :2] + targets[:, 2:]) * .5
                sizes = targets[:, 2:] - targets[:, :2]
                l1_targets.append(
                    np.concatenate(
                        ((centers - priors[selected, :2]) /
                         priors[selected, 2:],
                         np.log(sizes / priors[selected, 2:] + 1e-8)),
                        axis=1))
        positive = np.concatenate(positive)
        count = jt.array([len(positive)]).float32()
        if jt.in_mpi:
            count = count.mpi_all_reduce('mean')
        denominator = max(float(count.item()), 1.)
        losses = dict(loss_obj=self.loss_obj(obj, jt.array(object_targets)) /
                      denominator)
        if len(positive):
            indices = to_indices(positive)
            losses['loss_cls'] = self.loss_cls(
                cls.reshape(-1, self.num_classes)[indices],
                jt.array(np.concatenate(cls_targets))) / denominator
            losses['loss_bbox'] = self.loss_bbox(
                boxes.reshape(-1, 4)[indices],
                jt.array(np.concatenate(box_targets))) / denominator
            if self.use_l1:
                losses['loss_l1'] = self.loss_l1(
                    deltas.reshape(-1, 4)[indices],
                    jt.array(np.concatenate(l1_targets))) / denominator
        else:
            losses.update(loss_cls=cls.sum() * 0, loss_bbox=boxes.sum() * 0)
            if self.use_l1:
                losses['loss_l1'] = deltas.sum() * 0
        return losses
