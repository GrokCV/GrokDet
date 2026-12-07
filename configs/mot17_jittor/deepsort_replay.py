"""DeepSORT: cached boxes plus native Jittor image crops and ReID embeddings."""
_base_ = ['../deepsort/deepsort_faster-rcnn_r50_fpn_8xb2-4e_mot17halftrain_test-mot17halfval.py']
model = dict(detector=None)
train_cfg = None
