"""Write explicit, matched configurations for the cloud smoke experiments."""
import copy
import argparse
from pathlib import Path

from mmengine.config import Config

ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    'yolact': 'configs/yolact/yolact_r50_1xb8-55e_coco.py',
    'mask_rcnn': 'configs/mask_rcnn/mask-rcnn_r50_fpn_1x_coco.py',
    'panoptic_fpn': 'configs/panoptic_fpn/panoptic-fpn_r50_fpn_1x_coco.py',
}
WEIGHTS = {
    'jittor': {'yolact': 'yolact-last-jittor.pkl', 'mask_rcnn': 'jittor-last.pkl', 'panoptic_fpn': 'panoptic-jittor.pkl'},
    'pytorch': {'yolact': 'yolact-torch.pth', 'mask_rcnn': 'mask-rcnn-torch.pth', 'panoptic_fpn': 'panoptic-torch.pth'},
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', required=True, type=Path)
    parser.add_argument('--weights-root', required=True, type=Path)
    args = parser.parse_args()
    data_root = str(args.data_root.resolve()) + '/'
    for backend in ('jittor', 'pytorch'):
        for name, relative in MODELS.items():
            cfg = Config.fromfile(str(ROOT / relative))
            cfg.model.backbone.init_cfg = None
            panoptic = name == 'panoptic_fpn'
            shape = (550, 550) if name == 'yolact' else (640, 640)
            pipeline = [dict(type='LoadImageFromFile'),
                        dict(type='LoadPanopticAnnotations') if panoptic else
                        dict(type='LoadAnnotations', with_bbox=True, with_mask=True),
                        dict(type='Resize', scale=shape, keep_ratio=False),
                        dict(type='PackDetInputs')]
            prefix = dict(img='train2017/')
            if panoptic:
                prefix['seg'] = 'annotations/panoptic_train2017/'
            dataset = dict(type='CocoPanopticDataset' if panoptic else 'CocoDataset',
                           data_root=data_root, ann_file='annotations/panoptic_train32.json' if panoptic else
                           'annotations/instances_train32.json', data_prefix=prefix,
                           filter_cfg=dict(filter_empty_gt=True, min_size=1), pipeline=pipeline,
                           serialize_data=False)
            cfg.train_dataloader = dict(batch_size=1, num_workers=0,
                                        sampler=dict(type='DefaultSampler', shuffle=False),
                                        dataset=dataset)
            val_dataset = copy.deepcopy(dataset)
            val_dataset.update(test_mode=True, indices=2)
            cfg.val_dataloader = dict(batch_size=1, num_workers=0,
                                      sampler=dict(type='DefaultSampler', shuffle=False), dataset=val_dataset)
            cfg.test_dataloader = copy.deepcopy(cfg.val_dataloader)
            cfg.val_evaluator = dict(type='SegmentationSmokeMetric')
            cfg.test_evaluator = copy.deepcopy(cfg.val_evaluator)
            cfg.custom_imports = dict(imports=['tools.training_audit'], allow_failed_imports=False)
            cfg.train_cfg = dict(type='IterBasedTrainLoop', max_iters=200, val_interval=1000)
            cfg.optim_wrapper = dict(type='OptimWrapper', optimizer=dict(
                type='SGD', lr=0.0001 if name == 'yolact' else 0.001,
                momentum=0.9, weight_decay=0.0005 if name == 'yolact' else 0.0001))
            cfg.param_scheduler = [dict(type='MultiStepLR', begin=0, end=206, by_epoch=False,
                                        milestones=[150], gamma=0.1)]
            cfg.auto_scale_lr = dict(enable=False)
            cfg.default_hooks = dict(
                timer=dict(type='IterTimerHook'), logger=dict(type='LoggerHook', interval=20),
                param_scheduler=dict(type='ParamSchedulerHook'),
                checkpoint=dict(type='CheckpointHook', by_epoch=False, interval=100, max_keep_ckpts=2))
            cfg.custom_hooks = [dict(type='TrainingAuditHook')]
            cfg.visualizer = dict(type='DetLocalVisualizer', vis_backends=[dict(type='LocalVisBackend')], name='visualizer')
            cfg.log_processor = dict(type='LogProcessor', window_size=20, by_epoch=False)
            cfg.env_cfg = dict(cudnn_benchmark=False, mp_cfg=dict(mp_start_method='fork', opencv_num_threads=0),
                               dist_cfg=dict(backend='nccl'))
            cfg.randomness = dict(seed=2026, deterministic=False)
            cfg.load_from = str(args.weights_root.resolve() / WEIGHTS[backend][name])
            cfg.work_dir = f'work_dirs/{name}_{backend}_training'
            cfg.checkpoint_cfg = dict(load_strict=True, resume_strict=True)
            destination = ROOT / f'configs/experiments/{backend}'
            destination.mkdir(parents=True, exist_ok=True)
            cfg.dump(str(destination / f'{name}_train_smoke.py'))
            cfg.load_from = None
            cfg.train_cfg.max_iters = 205
            cfg.work_dir = f'work_dirs/{name}_{backend}_resume'
            cfg.dump(str(ROOT / f'configs/experiments/{backend}/{name}_train_resume.py'))
    print('CONFIGS_DONE')


if __name__ == '__main__':
    main()
