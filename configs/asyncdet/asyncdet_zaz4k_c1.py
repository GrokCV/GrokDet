# =========================================================
# Config: AsyncDet for ZAZ4K, local C1 P1
#
# Reproduces the old P1 branch:
#   raw image crop -> local stem -> P1
# Stage 2 uses P1-P4 with strides [2, 4, 8, 16].
# =========================================================

_base_ = './asyncdet_zaz4k.py'

model = dict(
    neck=dict(num_outs=3),
    local_p1=dict(
        enabled=True,
        mode='c1',
        in_channels=3,
        stem_channels=64,
        mid_channels=128,
        out_channels=256,
        fpn_levels=3),
    bbox_head=dict(
        strides=[2, 4, 8, 16],
        regress_ranges=(
            (-1, 16),
            (-1, 32),
            (32, 64),
            (64, 1e8),
        )),
    test_cfg=dict(
        _delete_=True,
        nms_pre=1000,
        min_bbox_size=0,
        score_thr=0.03,
        nms=dict(
            type='truncated_nms',
            iou_threshold=0.5,
            ioi_threshold=0.3,
            ioo_threshold=0.3,
            class_agnostic=True),
        max_per_img=100))

# C1 stem has a higher memory footprint than the parent P2-P5 config.
train_dataloader = dict(batch_size=8, num_workers=8)
val_dataloader = dict(batch_size=8, num_workers=8)
