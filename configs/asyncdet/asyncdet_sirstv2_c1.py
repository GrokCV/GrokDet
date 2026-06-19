# =========================================================
# Config: AsyncDet for SIRSTv2, local C1 P1
#
# raw image crop -> local stem -> P1
# Stage 2 uses P1-P4 with strides [2, 4, 8, 16].
# =========================================================

_base_ = './asyncdet_sirstv2.py'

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
            (16, 32),
            (32, 64),
            (64, 1e8),
        )))
