"""Prototype masks and instance mask assembly for YOLACT inference."""

import jittor as jt
from jittor import nn


class BilinearUpsample(nn.Module):
    def __init__(self, scale_factor):
        super().__init__()
        self.scale_factor = scale_factor

    def execute(self, feature):
        return nn.interpolate(feature, scale_factor=self.scale_factor,
                              mode='bilinear', align_corners=False)


class SegmentationModule(nn.Module):
    """Retain the auxiliary convolution carried by the trained checkpoint."""

    def __init__(self, in_channels, num_classes):
        super().__init__()
        self.segm_conv = nn.Conv(in_channels, num_classes, 1)


class YOLACTProtonet(nn.Module):
    """Generate prototypes and combine them with a coefficient vector per box."""

    def __init__(self, num_classes, in_channels=256,
                 proto_channels=(256, 256, 256, None, 256, 32),
                 proto_kernel_sizes=(3, 3, 3, -2, 3, 1),
                 include_last_relu=True, num_protos=32, with_seg_branch=True,
                 loss_mask_weight=None, loss_segm=None, max_masks_to_train=None):
        super().__init__()
        if len(proto_channels) != len(proto_kernel_sizes) or proto_channels[-1] != num_protos:
            raise ValueError('Prototype layers must end with num_protos channels')
        self.max_masks_to_train = int(max_masks_to_train or 100)
        self.loss_mask_weight = float(loss_mask_weight or 6.125)
        self.segm_branch = (SegmentationModule(in_channels, num_classes)
                            if with_seg_branch else None)
        layers = []
        for channels, kernel in zip(proto_channels, proto_kernel_sizes):
            if kernel > 0:
                layer = nn.Conv(in_channels, channels, kernel, padding=kernel // 2)
            elif channels is None:
                layer = BilinearUpsample(-kernel)
            else:
                layer = nn.ConvTranspose(in_channels, channels, -kernel, padding=kernel // 2)
            layers.extend((layer, nn.ReLU()))
            if channels is not None:
                in_channels = channels
        self.protonet = nn.Sequential(*(layers if include_last_relu else layers[:-1]))

    def execute(self, feature):
        return self.protonet(feature)

    def predict(self, prototypes, boxes, coeffs, sample, cfg):
        out_h, out_w = sample.ori_shape[:2]
        if not boxes.shape[0]:
            return jt.zeros((0, out_h, out_w), dtype='bool')

        channels, height, width = prototypes.shape
        masks = jt.matmul(coeffs, prototypes.reshape(channels, -1)).sigmoid()
        masks = masks.reshape(-1, height, width)
        img_h, img_w = sample.img_shape[:2]
        x1 = (boxes[:, 0] / img_w * width - 1).maximum(0)
        x2 = (boxes[:, 2] / img_w * width + 1).minimum(width)
        y1 = (boxes[:, 1] / img_h * height - 1).maximum(0)
        y2 = (boxes[:, 3] / img_h * height + 1).minimum(height)
        x = jt.arange(width).reshape(1, 1, width)
        y = jt.arange(height).reshape(1, height, 1)
        inside = ((x >= x1[:, None, None]) & (x < x2[:, None, None]) &
                  (y >= y1[:, None, None]) & (y < y2[:, None, None]))
        resized = nn.interpolate((masks * inside).unsqueeze(0), size=(out_h, out_w),
                                 mode='bilinear', align_corners=False)[0]
        masks = resized > cfg['mask_thr']
        return (masks * 255).uint8() if cfg['mask_thr_binary'] < 0 else masks
