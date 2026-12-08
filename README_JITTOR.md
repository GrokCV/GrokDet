# GrokDet Jittor Backend

GrokDet provides a native [Jittor](https://github.com/Jittor/jittor) backend (`models_jt/`) that mirrors the PyTorch module hierarchy and shares the same configs, `train.py`, and `test.py` entry points.

## 1. Create a Conda Environment

```bash
conda create -n grokdet-jittor python=3.10 -y
conda activate grokdet-jittor
```

## 2. Install Jittor and Dependencies

On Linux, Jittor compiles C++/CUDA kernels on first import. Make sure `g++` is available. For NVIDIA GPU support, see the [Jittor CUDA setup](https://github.com/Jittor/jittor#optional-step-4-enable-cuda).

> **Note:** Jittor 1.3.x requires `numpy<2.0`. Pinning `opencv-python<4.12` and `matplotlib<3.10` prevents `pip` from upgrading `numpy` to 2.x.

```bash
pip install jittor "numpy<2.0" "opencv-python<4.12" "matplotlib<3.10" \
  scipy pyyaml pycocotools tqdm shapely addict rich termcolor \
  terminaltables yapf packaging pillow

python -m jittor.test.test_cuda
```

Optional task dependencies:

- **Panoptic FPN**: `pip install panopticapi`
- **Multi-Object Tracking (MOT17)**: `pip install motmetrics lap scikit-learn`

## 3. Select the Jittor Backend

When only Jittor is installed, GrokDet automatically selects the `jittor` backend. If both PyTorch and Jittor are installed in the same environment, GrokDet defaults to PyTorch; set `GROKDET_BACKEND=jittor` to select Jittor:

```bash
export GROKDET_BACKEND=jittor
python train.py configs/fcos/fcos_r50-caffe_fpn_gn-head_1x_coco.py --device cuda
```

## 4. Convert PyTorch / MMDetection Checkpoints

The Jittor runtime does not depend on PyTorch. `load_checkpoint` can load aligned `.pth` weights directly via `jt.load`, or you can convert official PyTorch/MMDetection `.pth` weights offline with `tools/convert_checkpoint.py` for strict shape/key verification:

```bash
# Step 1 (PyTorch env): export tensors to .npz
python -m tools.convert_checkpoint export \
  /data/weights/fcos_r50_caffe_fpn_gn-head_1x_coco-821213aa.pth /tmp/fcos.npz

# Step 2 (Jittor env): map keys, verify shapes, and save Jittor .pkl
GROKDET_BACKEND=jittor python -m tools.convert_checkpoint convert \
  /tmp/fcos.npz /data/weights/fcos_jittor.pkl \
  --config configs/fcos/fcos_r50-caffe_fpn_gn-head_1x_coco.py
```

## 5. Train, Resume, and Evaluate

Place `train2017/`, `val2017/`, and `annotations/instances_*.json` under the config's COCO data root. Grounding DINO also needs the uncased BERT vocabulary; set `GROKDET_BERT_VOCAB` to the local `vocab.txt`.

```bash
export GROKDET_BACKEND=jittor

# Evaluate on COCO val2017
python test.py configs/fcos/fcos_r50-caffe_fpn_gn-head_1x_coco.py \
  /data/weights/fcos_jittor.pkl --device cuda

# Fine-tune or train from converted weights, then resume from a checkpoint
python train.py configs/fcos/fcos_r50-caffe_fpn_gn-head_1x_coco.py --device cuda \
  --load-from /data/weights/fcos_jittor.pkl
python train.py configs/fcos/fcos_r50-caffe_fpn_gn-head_1x_coco.py --device cuda \
  --resume-from /path/to/run/epoch_1.pth
```

GrokDet saves the model, optimizer, learning-rate scheduler, training counters, and data-augmentation RNG state in its native Jittor checkpoint.

## 6. Detailed Guide

For official reference weights, memory/precision tuning, segmentation details, MOT17 replay usage, and benchmark records, see [docs/jittor.md](docs/jittor.md).

## 7. Supported Algorithms

### Object Detection

| Algorithm | Training | Inference | Reference Config | Notes |
| :--- | :---: | :---: | :--- | :--- |
| **FCOS** | ✅ | ✅ | `configs/fcos/fcos_r50-caffe_fpn_gn-head_1x_coco.py` | ResNet + FPN + GN head |
| **RetinaNet** | ✅ | ✅ | `configs/retinanet/retinanet_r50_fpn_1x_coco.py` | Single-stage anchor detector |
| **Faster R-CNN** | ✅ | ✅ | `configs/faster_rcnn/faster-rcnn_r50_fpn_1x_coco.py` | Two-stage detector |
| **DINO** | ✅ | ✅ | `configs/dino/dino-4scale_r50_8xb2-12e_coco.py` | 4-scale Transformer detector |
| **Grounding DINO** | ✅ | ✅ | `configs/grounding_dino/grounding_dino_swin-t_finetune_16xb2_1x_coco.py` | Vision-language; requires BERT `vocab.txt` |

### Segmentation

| Algorithm | Type | Training | Inference | Reference Config | Notes |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **YOLACT** | Instance | ✅ | ✅ | `configs/yolact/yolact_r50_1xb8-55e_coco.py` | Single-stage instance segmentation |
| **Mask R-CNN** | Instance | ✅ | ✅ | `configs/mask_rcnn/mask-rcnn_r50_fpn_1x_coco.py` | Two-stage instance segmentation |
| **Panoptic FPN** | Panoptic | ✅ | ✅ | `configs/panoptic_fpn/panoptic-fpn_r50_fpn_1x_coco.py` | Requires `panopticapi` |

### Multi-Object Tracking

For detection replay, load the reference config, set `cfg.model.detector = None` before building the model, and supply detections in each frame’s `pred_instances`. See the [MOT17 inference example](docs/jittor.md#最小推理示例).

| Algorithm | Training | Inference | Reference Config | Notes |
| :--- | :---: | :---: | :--- | :--- |
| **SORT** | N/A | ✅ | `configs/sort/sort_faster-rcnn_r50_fpn_8xb2-4e_mot17halftrain_test-mot17halfval.py` | Training-free tracker (train detector separately); requires `motmetrics` |
| **DeepSORT** | — | ✅ | `configs/deepsort/deepsort_faster-rcnn_r50_fpn_8xb2-4e_mot17halftrain_test-mot17halfval.py` | Detection-replay + Jittor ReID inference (ReID training not yet implemented); requires `motmetrics`, `scikit-learn` |
| **ByteTrack** | — | ✅ | `configs/bytetrack/bytetrack_yolox_x_8xb4-80e_crowdhuman-mot17halftrain_test-mot17halfval.py` | Detection-replay inference (YOLOX not yet ported); requires `lap` |
