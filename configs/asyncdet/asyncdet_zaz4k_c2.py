# =========================================================
# Config: AsyncDet for ZAZ4K, local C2 + P2 concat
#
# Experimental branch:
#   cropped C2 -> lateral
#   concat(lateral C2, local FPN P2) -> fuse conv -> enhanced P2
# Stage 2 uses enhanced P2 plus P3-P5 with strides [4, 8, 16, 32].
# =========================================================

_base_ = './asyncdet_zaz4k_p1.py'

model = dict(
    neck=dict(num_outs=4),
    local_p1=dict(
        _delete_=True,
        enabled=True,
        mode='c2_p2_concat',
        c2_channels=256,
        out_channels=256,
        fpn_levels=4),
    bbox_head=dict(
        strides=[4, 8, 16, 32],
        regress_ranges=(
            (-1, 32),
            (32, 64),
            (64, 128),
            (128, 1e8),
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
