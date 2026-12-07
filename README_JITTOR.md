# GrokDet Jittor Setup

### 1. Create a Conda environment

```bash
conda create -n grokdet-jittor python=3.10 -y
conda activate grokdet-jittor
```

### 2. Install Jittor and dependencies

On Linux, Jittor compiles C++/CUDA kernels on first import. Make sure `g++` is available. For NVIDIA GPU support, see the [Jittor CUDA setup](https://github.com/Jittor/jittor#optional-step-4-enable-cuda).

> **Note:** Jittor 1.3.x requires `numpy<2.0`. Pinning `opencv-python<4.12` and `matplotlib<3.10` prevents `pip` from upgrading `numpy` to 2.x.

```bash
pip install jittor "numpy<2.0" "opencv-python<4.12" "matplotlib<3.10" \
  scipy pyyaml pycocotools tqdm shapely addict rich termcolor \
  terminaltables yapf packaging pillow

python -m jittor.test.test_cuda
```

### 3. Run GrokDet with Jittor

When only Jittor is installed, GrokDet automatically selects the `jittor` backend. If both PyTorch and Jittor are installed in the same environment, GrokDet defaults to PyTorch; set `GROKDET_BACKEND=jittor` to select Jittor:

```bash
export GROKDET_BACKEND=jittor
python train.py configs/fcos/fcos_r50-caffe_fpn_gn-head_1x_coco.py --device cuda
```

### 4. Convert PyTorch / MMDetection Checkpoints

The Jittor runtime does not depend on PyTorch. To use official PyTorch/MMDetection `.pth` weights on Jittor, convert them offline with `tools/convert_checkpoint.py`:

```bash
# Step 1 (PyTorch env): export tensors to .npz
python -m tools.convert_checkpoint export \
  /data/weights/fcos_r50_caffe_fpn_gn-head_1x_coco-821213aa.pth /tmp/fcos.npz

# Step 2 (Jittor env): map keys, verify shapes, and save Jittor .pkl
GROKDET_BACKEND=jittor python -m tools.convert_checkpoint convert \
  /tmp/fcos.npz /data/weights/fcos_jittor.pkl \
  --config configs/fcos/fcos_r50-caffe_fpn_gn-head_1x_coco.py
```

### 5. Train, Resume, and Evaluate

Place `train2017/`, `val2017/` and their `annotations/instances_*.json` under the config's COCO data root. Grounding DINO also needs the uncased BERT vocabulary; set `GROKDET_BERT_VOCAB` to the local `vocab.txt`.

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

GrokDet saves the model, optimizer, learning-rate scheduler, training counters and data-augmentation RNG state in its native Jittor checkpoint.

### 6. Detailed Model Guides

- Detection models (FCOS, RetinaNet, Faster R-CNN, DINO, Grounding DINO): [docs/jittor-detection.md](docs/jittor-detection.md)
- Segmentation models (YOLACT, Mask R-CNN, Panoptic FPN): [docs/jittor-segmentation-training.md](docs/jittor-segmentation-training.md)
- Tracking inference (SORT, DeepSORT, ByteTrack): [docs/mot17_jittor_migration.md](docs/mot17_jittor_migration.md)
