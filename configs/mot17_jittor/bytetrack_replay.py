"""ByteTrack inference with externally supplied detections on native Jittor."""
_base_ = ['../bytetrack/bytetrack_yolox_x_8xb4-80e_crowdhuman-mot17halftrain_test-mot17halfval.py']
model = dict(detector=None)
train_cfg = None
test_cfg = dict(type='TestLoop', fp16=False)
