# =========================================================
# Config: AsyncDet for ZAZ4K (Full Config)
# 共享 Backbone + Feature Crop + 局部 FPN
#
# 输入: 1024x1024
# Stage 1: GridScreeningHead (Grid32 筛选)
# Stage 2: FCOS (P2-P5, 64x64 crop 精细检测)
# =========================================================

_base_ = [
    '../_base_/schedules/schedule_1x.py',
    '../_base_/default_runtime.py'
]
TEST_THRESHOLD = 0.03
# AsyncDet 的两阶段训练在部分 batch/rank 上会动态跳过 Stage 2 分支，
# 当前实现已通过 dummy loss 保证 Stage 2 参数图在各 rank 一致，
# 因此关闭 find_unused_parameters 以避免额外图遍历与通信干扰。
model_wrapper_cfg = dict(
    type='MMDistributedDataParallel',
    find_unused_parameters=False)

# 1. 数据集元信息
data_root = 'data/zaz4k'
dataset_type = 'CocoDataset'
metainfo = dict(classes=('target',), palette=[(220, 20, 60)])

# Stage1 label 模式
screen_target_mode = 'point_ignore'

# 2. 模型配置
model = dict(
    type='AsyncDet',
    data_preprocessor=dict(
        type='DetDataPreprocessor',
        mean=[102.9801, 115.9465, 122.7717],
        std=[1.0, 1.0, 1.0],
        bgr_to_rgb=False,
        pad_size_divisor=32),

    # ========== 共享 Backbone：与 FCOS/RetinaNet r50-caffe 对齐 ==========
    backbone=dict(
        type='ResNet',
        depth=50,
        num_stages=4,
        out_indices=(0, 1, 2, 3),  # C2, C3, C4, C5
        frozen_stages=1,
        norm_cfg=dict(type='BN', requires_grad=True),
        norm_eval=True,
        style='caffe',
        init_cfg=dict(
            type='Pretrained',
            checkpoint='open-mmlab://detectron2/resnet50_caffe')),

    # ========== Stage 1: GridScreeningHead ==========
    screen_head=dict(
        type='GridScreeningHead',
        in_channels=2048,
        feat_channels=256,
        num_convs=2,
        dropout_rate=0.3,
        cdc_theta=0.5,
        use_offset_head=True,
        loss_cls=dict(
            type='FocalLoss',
            use_sigmoid=True,
            gamma=2.0,
            alpha=0.25,
            loss_weight=1.0)),

    # ========== 局部 FPN：输出 P2-P5，其中 P5 只参与 top-down，不送入 FCOS ==========
    neck=dict(
        type='CropFeaturePyramid',
        in_channels=[256, 512, 1024, 2048],
        out_channels=256,
        num_outs=3),

    # ========== 从 raw crop C1 + top-down P2 融合局部 P1，最终 Stage 2 使用 P1-P4 ==========
    local_p1=dict(
        enabled=True,
        in_channels=3,
        stem_channels=64,
        mid_channels=128,
        out_channels=256,
        fpn_levels=3),

    # ========== Stage 2: FCOSHead，使用 P1-P4 面向 32x32 以下小目标 ==========
    bbox_head=dict(
        type='FCOSHead',
        num_classes=1,
        in_channels=256,
        stacked_convs=4,
        feat_channels=256,

        # P1 来自 C1 lateral + upsample(P2)，P2-P4 来自局部 FPN
        strides=[2, 4, 8, 16],

        regress_ranges=(
            (-1, 16),       # P1
            (-1, 32),       # P2
            (32, 64),       # P3
            (64, 1e8),      # P4
        ),
        center_sampling=True,
        center_sample_radius=1.5,
        norm_on_bbox=True,
        centerness_on_reg=True,
        loss_cls=dict(
            type='FocalLoss',
            use_sigmoid=True,
            gamma=2.0,
            alpha=0.25,
            loss_weight=1.0),
        loss_bbox=dict(type='DIoULoss', loss_weight=1.0),
        loss_centerness=dict(
            type='CrossEntropyLoss',
            use_sigmoid=True,
            loss_weight=1.0)),

    crop_size=64,
    screen_stride=32,
    screen_conf_thr=TEST_THRESHOLD,
    max_stage1_crops=64,
    feature_expand=1,

    score_alpha=1.0,
    score_beta=1.0,

    train_cfg=dict(
        fine=dict(
            assigner=dict(
                type='MaxIoUAssigner',
                pos_iou_thr=0.5,
                neg_iou_thr=0.4,
                min_pos_iou=0,
                ignore_iof_thr=-1),
            allowed_border=-1,
            pos_weight=-1,
            debug=False)),
    test_cfg=dict(
        nms_pre=1000,
        final_nms_pre=1000,
        min_bbox_size=0,
        score_thr=0.03,
        # Switch to standard NMS with: nms=dict(type='nms', iou_threshold=0.5)
        nms=dict(
            type='truncated_nms',
            iou_threshold=0.5,
            ioi_threshold=0.3,
            ioo_threshold=0.3,
            class_agnostic=True),
        max_per_img=100)
)

# 3. 数据流水线
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='Resize', scale=(1024, 1024), keep_ratio=True),
    dict(type='Pad', size=(1024, 1024), pad_val=dict(img=0, masks=0, seg=255)),
    dict(type='RandomFlip', prob=0.5),
    dict(
        type='GridScreeningTargetGenerator',
        stride=32,
        mode=screen_target_mode,
        radius=1,
        crop_size=64,
        ignore_cover_thr=1.0,
        shrink_ratio=1.0),
    dict(type='PackDetInputs', meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape', 'gt_cls_map'))
]

val_pipeline = [
    dict(type='LoadImageFromFile', backend_args=None),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='Resize', scale=(1024, 1024), keep_ratio=True),
    dict(type='Pad', size=(1024, 1024)),
    dict(
        type='GridScreeningTargetGenerator',
        stride=32,
        mode=screen_target_mode,
        radius=1,
        crop_size=64,
        ignore_cover_thr=1.0,
        shrink_ratio=1.0),
    dict(type='PackDetInputs', meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape', 
                                         'scale_factor', 'gt_cls_map'))
]

# 4. 数据加载器 (ZAZ4K 路径配置)
train_dataloader = dict(
    batch_size=8,
    num_workers=8,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        metainfo=metainfo,
        ann_file='annotations/instances_train.json',
        data_prefix=dict(img='images/'),
        filter_cfg=dict(filter_empty_gt=False),
        pipeline=train_pipeline))

val_dataloader = dict(
    batch_size=8,
    num_workers=8,
    persistent_workers=True,
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        metainfo=metainfo,
        ann_file='annotations/instances_test.json',
        data_prefix=dict(img='images/'),
        test_mode=True,
        pipeline=val_pipeline))

test_dataloader = val_dataloader

# 5. 评估器
val_evaluator = [
    dict(
        type='CocoMetric',
        ann_file=data_root + '/annotations/instances_test.json',
        metric='bbox'),
    dict(
        type='GridScreeningMetric',
        cls_threshold=TEST_THRESHOLD,
        gt_pos_threshold=0.5)
]
test_evaluator = val_evaluator

# 6. 优化器 (端到端训练)
optim_wrapper = dict(
    _delete_=True,
    type='OptimWrapper',
    optimizer=dict(type='AdamW', lr=0.0001, weight_decay=0.0001),
    clip_grad=dict(max_norm=10, norm_type=2))

param_scheduler = [
    dict(
        type='LinearLR',
        start_factor=0.001,
        by_epoch=False,
        begin=0,
        end=500),
    dict(
        type='MultiStepLR',
        by_epoch=True,
        begin=0,
        milestones=[25],   # 在第 25 轮结束、第 26 轮开始时触发降低
        gamma=0.1)         # 降低为原来的 10%（也可以改成 0.5 等）
]

train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=50, val_interval=1)
val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')

# 7. 可视化
vis_backends = [
    dict(type='LocalVisBackend'),
    dict(type='TensorboardVisBackend')
]

visualizer = dict(
    type='DetLocalVisualizer',
    vis_backends=vis_backends,
    name='visualizer'
)

default_hooks = dict(
    timer=dict(type='IterTimerHook'),
    logger=dict(type='LoggerHook', interval=50),
    param_scheduler=dict(type='ParamSchedulerHook'),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    visualization=dict(type='DetVisualizationHook'),
    checkpoint=dict(
        type='LatestMetricCheckpointHook',
        interval=1,
        max_keep_ckpts=3,
        save_best='coco/bbox_mAP_50',  # AP50
        rule='greater',
        save_last=True
    )
)
