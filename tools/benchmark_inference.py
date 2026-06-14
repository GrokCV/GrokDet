"""Benchmark real-data FLOPs and FPS for GrokDet detectors."""

import argparse
import os
import sys
import time
from collections import Counter, defaultdict
from typing import Optional

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mmcv.cnn import get_model_complexity_info
from mmcv.cnn.utils.flops_counter import flops_to_string, params_to_string
from mmengine.config import Config, DictAction
from mmengine.logging import MMLogger
from mmengine.runner import load_checkpoint
from mmengine.utils.dl_utils import set_multi_processing

from runtime.builders import build_dataloader_from_cfg
from runtime.common import to_plain_dict
from runtime.dist import resolve_device
from test import resolve_load_strict
from utils.builder import build_dataset, build_detector


def parse_args():
    parser = argparse.ArgumentParser(
        description='Compute real-data FLOPs and FPS with one script.')
    parser.add_argument('config')
    parser.add_argument('checkpoint', nargs='?', default=None)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--warmup', type=int, default=10)
    parser.add_argument('--max-batches', type=int, default=100)
    parser.add_argument(
        '--input-shape',
        nargs=2,
        type=int,
        metavar=('H', 'W'),
        help='Static preprocessed shape. If omitted, real dataloader shapes are used.')
    parser.add_argument('--skip-flops', action='store_true')
    parser.add_argument('--skip-fps', action='store_true')
    parser.add_argument('--per-layer', action='store_true')
    parser.add_argument(
        '--profile-asyncdet',
        action='store_true',
        help='Report CUDA-synchronized AsyncDet stage timings during FPS.')
    parser.add_argument(
        '--cudnn-benchmark',
        action='store_true',
        help='Enable torch.backends.cudnn.benchmark for fixed-shape timing.')
    parser.add_argument('--load-strict', action='store_true')
    parser.add_argument('--no-load-strict', action='store_true')
    parser.add_argument(
        '--cfg-options',
        nargs='+',
        action=DictAction,
        help='Override config options, e.g. model.screen_conf_thr=0.05.')
    return parser.parse_args()


class AsyncDetStage1Wrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.backbone = model.backbone
        self.screen_head = model.screen_head

    def forward(self, x):
        features = self.backbone(x)
        return self.screen_head((features[-1],))


class AsyncDetStage2Wrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.neck = model.neck
        self.local_p1_stem = getattr(model, 'local_p1_stem', None)
        self.local_p1_fpn_levels = getattr(model, 'local_p1_fpn_levels', 3)
        self.bbox_head = model.bbox_head

    def forward(self, c2, c3, c4, c5, image_crop):
        fpn_features = self.neck((c2, c3, c4, c5))
        if self.local_p1_stem is not None:
            p1 = self.local_p1_stem(image_crop)
            fpn_features = (p1, *fpn_features[:self.local_p1_fpn_levels])
        return self.bbox_head(fpn_features)


def setup_runtime_environment(cfg) -> None:
    env_cfg = to_plain_dict(cfg.get('env_cfg', {}))
    mp_cfg = env_cfg.get('mp_cfg', {}) if isinstance(env_cfg, dict) else {}
    set_multi_processing(
        mp_start_method=mp_cfg.get('mp_start_method', 'fork'),
        opencv_num_threads=int(mp_cfg.get('opencv_num_threads', 0)),
        distributed=False)
    if isinstance(env_cfg, dict):
        torch.backends.cudnn.benchmark = bool(
            env_cfg.get('cudnn_benchmark', False))


def set_dataloader_batch_size(cfg, batch_size: int) -> None:
    for key in ('test_dataloader', 'val_dataloader'):
        if cfg.get(key, None) is not None:
            cfg[key]['batch_size'] = batch_size


def build_test_dataloader(cfg):
    dataloader_cfg = to_plain_dict(
        cfg.get('test_dataloader', cfg.get('val_dataloader', None)))
    if dataloader_cfg is None:
        raise KeyError('Config must define test_dataloader or val_dataloader.')
    dataset = build_dataset(dataloader_cfg['dataset'])
    return build_dataloader_from_cfg(
        dataloader_cfg, dataset, default_shuffle=False)


def is_asyncdet(model) -> bool:
    return all(
        hasattr(model, attr)
        for attr in ('screen_head', '_get_rois_from_heatmap', 'crop_size'))


def infer_batch_size(data_batch) -> int:
    if isinstance(data_batch, dict):
        if 'data_samples' in data_batch:
            return len(data_batch['data_samples'])
        if 'inputs' in data_batch and hasattr(data_batch['inputs'], 'shape'):
            return int(data_batch['inputs'].shape[0])
    return 1


def synchronize(device: torch.device) -> None:
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


class AsyncDetProfiler:
    def __init__(self, model, device: torch.device):
        self.device = device
        self.stats = defaultdict(lambda: [0.0, 0])
        self.originals = []
        self._install(model)

    def _wrap(self, obj, attr: str, name: str) -> None:
        if not hasattr(obj, attr):
            return
        original = getattr(obj, attr)

        def timed(*args, **kwargs):
            synchronize(self.device)
            start = time.perf_counter()
            result = original(*args, **kwargs)
            synchronize(self.device)
            elapsed = time.perf_counter() - start
            self.stats[name][0] += elapsed
            self.stats[name][1] += 1
            return result

        setattr(obj, attr, timed)
        self.originals.append((obj, attr, original))

    def _install(self, model) -> None:
        self._wrap(model.data_preprocessor, 'forward', 'data_preprocessor')
        self._wrap(model, 'extract_feat', 'stage1_extract_feat')
        self._wrap(model.screen_head, 'forward', 'stage1_screen_head')
        self._wrap(model, '_get_rois_from_heatmap', 'stage1_roi_select')
        self._wrap(model, '_feature_crop', 'feature_crop')
        self._wrap(model, '_image_crop', 'image_crop')
        if getattr(model, 'local_p1_stem', None) is not None:
            self._wrap(model.local_p1_stem, 'forward', 'local_p1_stem')
        self._wrap(model.neck, 'forward', 'local_fpn')
        self._wrap(model.bbox_head, 'forward', 'stage2_head_forward')
        self._wrap(model, '_decode_stage2_predictions', 'stage2_decode')
        self._wrap(model, '_apply_final_nms', 'final_nms')

    def reset(self) -> None:
        self.stats.clear()

    def restore(self) -> None:
        for obj, attr, original in reversed(self.originals):
            setattr(obj, attr, original)
        self.originals.clear()

    def summary(self, total_seconds: float, total_images: int):
        rows = []
        for name, (seconds, calls) in self.stats.items():
            rows.append({
                'name': name,
                'seconds': seconds,
                'calls': calls,
                'ms_per_img': seconds * 1000.0 / max(total_images, 1),
                'avg_ms': seconds * 1000.0 / max(calls, 1),
                'pct': seconds * 100.0 / max(total_seconds, 1e-12),
            })
        return sorted(rows, key=lambda item: item['seconds'], reverse=True)


def install_crop_counter(model):
    counter = []
    if not hasattr(model, '_get_rois_from_heatmap'):
        return counter

    original = model._get_rois_from_heatmap

    def wrapped(*args, **kwargs):
        result = original(*args, **kwargs)
        centers = result[0] if isinstance(result, tuple) else None
        counter.append(0 if centers is None else int(centers.shape[0]))
        return result

    model._get_rois_from_heatmap = wrapped
    return counter


def summarize_crops(crops):
    if not crops:
        return None
    return {
        'avg': sum(crops) / len(crops),
        'min': min(crops),
        'max': max(crops),
        'images': len(crops),
    }


def benchmark_fps(model,
                  cfg,
                  device,
                  warmup: int,
                  max_batches: int,
                  profile_asyncdet: bool = False):
    dataloader = build_test_dataloader(cfg)
    profiler = AsyncDetProfiler(
        model, device) if profile_asyncdet and is_asyncdet(model) else None
    crop_counter = install_crop_counter(model)
    total_time = 0.0
    total_images = 0
    measured_batches = 0
    measured_crops = []
    target_batches = len(dataloader) if max_batches <= 0 else min(
        len(dataloader), warmup + max_batches)

    try:
        with torch.inference_mode():
            for batch_idx, data_batch in enumerate(dataloader):
                if batch_idx >= target_batches:
                    break
                if profiler is not None and batch_idx == warmup:
                    profiler.reset()
                crop_start = len(crop_counter)
                synchronize(device)
                start = time.perf_counter()
                model.test_step(data_batch)
                synchronize(device)
                elapsed = time.perf_counter() - start

                if batch_idx >= warmup:
                    total_time += elapsed
                    total_images += infer_batch_size(data_batch)
                    measured_batches += 1
                    measured_crops.extend(crop_counter[crop_start:])
    finally:
        if profiler is not None:
            profiler.restore()

    if measured_batches == 0 or total_images == 0:
        raise RuntimeError('No measured batches. Lower --warmup or increase dataset size.')

    stats = {
        'images': total_images,
        'batches': measured_batches,
        'seconds': total_time,
        'fps': total_images / total_time,
        'ms_per_img': total_time * 1000.0 / total_images,
        'crop_stats': summarize_crops(measured_crops),
    }
    if profiler is not None:
        stats['profile'] = profiler.summary(total_time, total_images)
    return stats


def collect_real_shapes(model, cfg, max_batches: int):
    dataloader = build_test_dataloader(cfg)
    target_batches = len(dataloader) if max_batches <= 0 else min(
        len(dataloader), max_batches)
    shapes = Counter()

    with torch.inference_mode():
        for batch_idx, data_batch in enumerate(dataloader):
            if batch_idx >= target_batches:
                break
            data = model.data_preprocessor(data_batch, False)
            inputs = data['inputs']
            batch_size, channels, height, width = inputs.shape
            shapes[(channels, height, width)] += batch_size

    if not shapes:
        raise RuntimeError('No input shapes collected from real data.')
    return shapes


def clear_flops_state(model) -> None:
    for module in model.modules():
        for name in (
                '__flops__',
                '__params__',
                '__flops_handle__',
                '__batch_counter__',
                '__batch_counter_handle__'):
            if not hasattr(module, name):
                continue
            value = getattr(module, name)
            if name.endswith('_handle__'):
                value.remove()
            delattr(module, name)


def compute_model_flops(model, shape, per_layer: bool):
    clear_flops_state(model)
    return get_model_complexity_info(
        model,
        shape,
        print_per_layer_stat=per_layer,
        as_strings=False)


def feature_crop_shapes(model):
    shapes = []
    for level_idx, channels in enumerate(model.neck.in_channels):
        crop_size = model._get_feature_crop_size(level_idx)
        shapes.append((channels, crop_size, crop_size))
    return shapes


def make_stage2_input_constructor(model, device, dtype):
    shapes = feature_crop_shapes(model)
    crop_size = int(model.crop_size)

    def input_constructor(_):
        tensors = {
            f'c{idx + 2}': torch.empty(
                (1, *shape), device=device, dtype=dtype)
            for idx, shape in enumerate(shapes)
        }
        tensors['image_crop'] = torch.empty(
            (1, 3, crop_size, crop_size), device=device, dtype=dtype)
        return tensors

    return input_constructor


def compute_standard_flops(model, shape_counts, per_layer: bool):
    total_weight = sum(shape_counts.values())
    weighted_flops = 0.0
    counted_params = None
    per_shape = []
    for shape, count in sorted(shape_counts.items()):
        flops, params = compute_model_flops(model, shape, per_layer)
        counted_params = params if counted_params is None else counted_params
        weighted_flops += flops * count
        per_shape.append((shape, count, flops))
    return {
        'avg_flops': weighted_flops / total_weight,
        'counted_params': counted_params,
        'per_shape': per_shape,
    }


def compute_asyncdet_flops(model,
                           shape_counts,
                           crop_stats: Optional[dict],
                           per_layer: bool,
                           device: torch.device):
    dtype = next(model.parameters()).dtype
    stage1 = AsyncDetStage1Wrapper(model).to(device).eval()
    stage2 = AsyncDetStage2Wrapper(model).to(device).eval()

    total_weight = sum(shape_counts.values())
    weighted_stage1 = 0.0
    per_shape = []
    for shape, count in sorted(shape_counts.items()):
        clear_flops_state(stage1)
        stage1_flops, stage1_params = get_model_complexity_info(
            stage1,
            shape,
            print_per_layer_stat=per_layer,
            as_strings=False)
        weighted_stage1 += stage1_flops * count
        per_shape.append((shape, count, stage1_flops))

    clear_flops_state(stage2)
    stage2_flops, stage2_params = get_model_complexity_info(
        stage2,
        tuple(feature_crop_shapes(model)),
        input_constructor=make_stage2_input_constructor(model, device, dtype),
        print_per_layer_stat=per_layer,
        as_strings=False)

    if crop_stats is not None:
        num_crops = crop_stats['avg']
    elif getattr(model, 'max_stage1_crops', None) is not None:
        num_crops = model.max_stage1_crops
    else:
        _, height, width = next(iter(shape_counts.keys()))
        num_crops = (height // model.screen_stride) * (width // model.screen_stride)

    avg_stage1 = weighted_stage1 / total_weight
    return {
        'avg_flops': avg_stage1 + stage2_flops * num_crops,
        'stage1_flops': avg_stage1,
        'stage2_flops_per_crop': stage2_flops,
        'crop_count_used': num_crops,
        'stage1_params': stage1_params,
        'stage2_params': stage2_params,
        'per_shape': per_shape,
    }


def print_results(model, flops_stats, fps_stats, shape_counts, async_model: bool):
    total_params = sum(p.numel() for p in model.parameters())
    print('\n=== Inference Benchmark ===')
    print(f'Model: {model.__class__.__name__}')
    print('Input shapes:')
    for shape, count in sorted(shape_counts.items()):
        print(f'  {shape}: {count} images')

    if flops_stats is not None:
        print(f'Average FLOPs: {flops_to_string(flops_stats["avg_flops"])}')
        if async_model:
            print(f'Stage1 FLOPs: {flops_to_string(flops_stats["stage1_flops"])}')
            print(
                'Stage2 FLOPs/crop: '
                f'{flops_to_string(flops_stats["stage2_flops_per_crop"])}')
            print(f'Crop count used: {flops_stats["crop_count_used"]:.2f}')
        else:
            print(f'Counted params: {params_to_string(flops_stats["counted_params"])}')
        print(f'Whole model params: {params_to_string(total_params)}')
        print('FLOPs note: data loading, ROIAlign, thresholding, NMS, and tensor indexing are not counted.')

    if fps_stats is not None:
        print(f'Images: {fps_stats["images"]}')
        print(f'Batches: {fps_stats["batches"]}')
        print(f'Measured time: {fps_stats["seconds"]:.4f} s')
        print(f'FPS: {fps_stats["fps"]:.2f} images/s')
        print(f'Latency: {fps_stats["ms_per_img"]:.2f} ms/image')
        if fps_stats['crop_stats'] is not None:
            stats = fps_stats['crop_stats']
            print(
                'Stage1 crops: '
                f'avg={stats["avg"]:.2f}, min={stats["min"]}, '
                f'max={stats["max"]}, images={stats["images"]}')
        if fps_stats.get('profile'):
            print('\nAsyncDet profile '
                  '(CUDA-synchronized; use for relative bottlenecks):')
            print('  stage                         ms/img   calls   total ms   pct')
            for row in fps_stats['profile']:
                print(
                    f'  {row["name"]:<28} '
                    f'{row["ms_per_img"]:>7.2f} '
                    f'{row["calls"]:>7d} '
                    f'{row["seconds"] * 1000.0:>10.2f} '
                    f'{row["pct"]:>5.1f}%')


def main():
    args = parse_args()
    cfg = Config.fromfile(args.config)
    if args.cfg_options is not None:
        cfg.merge_from_dict(args.cfg_options)
    set_dataloader_batch_size(cfg, args.batch_size)
    setup_runtime_environment(cfg)
    if args.cudnn_benchmark:
        torch.backends.cudnn.benchmark = True

    cfg.device = resolve_device(args.device, distributed=False)
    device = torch.device(cfg.device)
    model = build_detector(cfg.model)

    if args.checkpoint is not None:
        logger = MMLogger.get_instance(
            name='InferenceBenchmark',
            logger_name='InferenceBenchmark',
            log_level='INFO',
            distributed=False)
        load_checkpoint(
            model,
            args.checkpoint,
            map_location='cpu',
            strict=resolve_load_strict(args, cfg),
            logger=logger)
    elif not args.skip_fps:
        print('Warning: no checkpoint provided; FPS is skipped.')
        args.skip_fps = True

    model.to(device)
    model.eval()
    async_model = is_asyncdet(model)
    if async_model and torch.backends.cudnn.benchmark:
        print('Warning: cudnn.benchmark is enabled, but AsyncDet stage2 uses '
              'dynamic crop batch shapes. Disable it for reliable FPS/profile '
              'unless crop counts are fixed.')

    fps_stats = None
    if not args.skip_fps:
        fps_stats = benchmark_fps(
            model,
            cfg,
            device,
            args.warmup,
            args.max_batches,
            profile_asyncdet=args.profile_asyncdet)

    if args.input_shape is not None:
        height, width = args.input_shape
        shape_counts = Counter({(3, height, width): 1})
    else:
        shape_counts = collect_real_shapes(model, cfg, args.max_batches)

    flops_stats = None
    if not args.skip_flops:
        crop_stats = fps_stats['crop_stats'] if fps_stats is not None else None
        if async_model:
            flops_stats = compute_asyncdet_flops(
                model, shape_counts, crop_stats, args.per_layer, device)
        else:
            flops_stats = compute_standard_flops(
                model, shape_counts, args.per_layer)

    print_results(model, flops_stats, fps_stats, shape_counts, async_model)


if __name__ == '__main__':
    main()
