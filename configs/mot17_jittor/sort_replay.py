"""SORT inference with externally supplied detections on native Jittor."""
_base_ = ['../sort/sort_faster-rcnn_r50_fpn_8xb2-4e_mot17halftrain_test-mot17halfval.py']
model = dict(detector=None)
train_cfg = None
