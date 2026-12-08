import jittor as jt
from jittor import nn
import numpy as np
from mmengine.structures import PixelData


class BaseDataPreprocessor(nn.Module):
    """Minimal data preprocessor that converts NumPy inputs to ``jt.Var``."""

    def __init__(self) -> None:
        super().__init__()

    def execute(self, data, training=False):
        if isinstance(data, dict) and 'inputs' in data:
            inputs = data['inputs']
            if isinstance(inputs, np.ndarray):
                data = {**data, 'inputs': jt.array(inputs)}
            elif isinstance(inputs, (list, tuple)) and inputs and isinstance(
                    inputs[0], np.ndarray):
                data = {**data, 'inputs': jt.array(np.stack(inputs, axis=0))}
        return data


class DetDataPreprocessor(BaseDataPreprocessor):
    """Pad, normalize, and convert detection image batches to ``jt.Var``."""

    def __init__(self,
                 mean=None,
                 std=None,
                 pad_size_divisor: int = 1,
                 pad_value: float = 0.0,
                 bgr_to_rgb: bool = False,
                 rgb_to_bgr: bool = False,
                 pad_mask: bool = False,
                 mask_pad_value: int = 0,
                 pad_seg: bool = False,
                 seg_pad_value: int = 255,
                 batch_augments=None,
                 **kwargs) -> None:
        super().__init__()
        if bgr_to_rgb and rgb_to_bgr:
            raise ValueError('bgr_to_rgb and rgb_to_bgr cannot both be True')
        # Underscore-prefixed Vars stay out of Jittor state_dict / parameters.
        self._mean = (
            jt.array(np.asarray(mean, np.float32)).reshape(-1, 1, 1).stop_grad()
            if mean is not None else None
        )
        self._std = (
            jt.array(np.asarray(std, np.float32)).reshape(-1, 1, 1).stop_grad()
            if std is not None else None
        )
        self.divisor = max(1, int(pad_size_divisor))
        self.pad_value = float(pad_value)
        self.reverse = bool(bgr_to_rgb or rgb_to_bgr)
        self.pad_mask = bool(pad_mask)
        self.mask_pad_value = mask_pad_value
        self.pad_seg = bool(pad_seg)
        self.seg_pad_value = seg_pad_value
        from utils.builder import build_from_config
        self.batch_augments = nn.ModuleList([
            build_from_config(cfg, ['models.data_preprocessors'])
            for cfg in (batch_augments or [])])

    def execute(self, data, training=False):
        images = data['inputs']
        samples = data['data_samples']
        if isinstance(images, (np.ndarray, jt.Var)):
            if images.ndim == 4:
                images = [images[i] for i in range(images.shape[0])]
            elif images.ndim == 3:
                images = [images]

        h = max(int(im.shape[1]) for im in images)
        w = max(int(im.shape[2]) for im in images)
        h = int(((h + self.divisor - 1) // self.divisor) * self.divisor)
        w = int(((w + self.divisor - 1) // self.divisor) * self.divisor)

        outputs = []
        for im, sample in zip(images, samples):
            im_h, im_w = int(im.shape[1]), int(im.shape[2])
            var = im if isinstance(im, jt.Var) else jt.array(im)
            var = var.float32()
            if self.reverse and var.shape[0] == 3:
                var = var[[2, 1, 0]]
            if self._mean is not None:
                var = var - self._mean
            if self._std is not None:
                var = var / self._std
            pad_right = w - im_w
            pad_bottom = h - im_h
            if pad_right > 0 or pad_bottom > 0:
                var = nn.pad(var, (0, pad_right, 0, pad_bottom), value=self.pad_value)
            outputs.append(var)

            pad_shape = tuple(
                int((size + self.divisor - 1) // self.divisor * self.divisor)
                for size in (im_h, im_w))
            sample.set_metainfo(dict(batch_input_shape=(h, w), pad_shape=pad_shape))
            if training and self.pad_mask and 'masks' in sample.gt_instances:
                sample.gt_instances.masks = sample.gt_instances.masks.pad(
                    (h, w), pad_val=self.mask_pad_value)
            if training and self.pad_seg and 'gt_sem_seg' in sample:
                segmentation = sample.gt_sem_seg.sem_seg
                padded = np.full((1, h, w), self.seg_pad_value, dtype=segmentation.dtype)
                padded[:, :segmentation.shape[1], :segmentation.shape[2]] = segmentation
                sample.gt_sem_seg = PixelData(
                    sem_seg=padded, metainfo=sample.gt_sem_seg.metainfo)
        inputs = jt.stack(outputs, dim=0)
        if training:
            for augment in self.batch_augments:
                inputs, samples = augment(inputs, samples)
        return dict(inputs=inputs, data_samples=samples)


class BatchSyncRandomResize(nn.Module):
    """YOLOX multi-scale batches; chosen size survives checkpoint resume."""

    def __init__(self, random_size_range, interval=10, size_divisor=32):
        super().__init__()
        if interval < 1 or size_divisor < 1:
            raise ValueError('Resize interval and size_divisor must be positive')
        self.size_range = tuple(round(x / size_divisor) for x in random_size_range)
        if not 0 < self.size_range[0] <= self.size_range[1]:
            raise ValueError('Invalid random_size_range')
        self.interval, self.divisor = interval, size_divisor
        self._state_key = 'jittor_batch_resize/' + repr((self.size_range, interval, size_divisor))

    def execute(self, inputs, data_samples):
        import random
        from mmengine.logging import MessageHub
        from mmengine.dist import broadcast_object_list, get_rank
        hub = MessageHub.get_current_instance()
        height, width = inputs.shape[-2:]
        size = tuple(hub.get_info(self._state_key) or (height, width))
        sy, sx = size[0] / height, size[1] / width
        if sy != 1 or sx != 1:
            inputs = nn.interpolate(inputs, size=size, mode='bilinear', align_corners=False)
            for sample in data_samples:
                sample.set_metainfo(dict(
                    img_shape=(int(sample.img_shape[0] * sy), int(sample.img_shape[1] * sx)),
                    pad_shape=(int(sample.pad_shape[0] * sy), int(sample.pad_shape[1] * sx)),
                    batch_input_shape=size))
                for field in ('gt_instances', 'ignored_instances'):
                    if field in sample:
                        instances = sample.get(field)
                        boxes = instances.bboxes
                        scale = np.array([sx, sy, sx, sy], dtype=np.float32)
                        instances.bboxes = boxes * (jt.array(scale) if isinstance(boxes, jt.Var) else scale)
        if ((hub.get_info('iter') or 0) + 1) % self.interval == 0:
            next_size = [None]
            if get_rank() == 0:
                units = random.randint(*self.size_range)
                next_size[0] = (self.divisor * units,
                                self.divisor * max(1, int(width / height * units)))
            broadcast_object_list(next_size)
            size = tuple(next_size[0])
        hub.update_info(self._state_key, size)
        return inputs, data_samples
