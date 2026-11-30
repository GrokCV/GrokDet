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

### Train and resume a COCO detector

The single-GPU FP32 training entry supports the R50-FPN Faster R-CNN and
RetinaNet, Caffe R50-FPN FCOS, four-scale R50 DINO and Swin-T COCO Grounding
DINO configurations listed in [the experiments](experients/README.md).
Place `train2017/`, `val2017/` and their `annotations/instances_*.json`
under the config's COCO data root. Grounding DINO also needs the uncased BERT
vocabulary. Set `GROKDET_BERT_VOCAB` to the local `vocab.txt`. Its COCO
fine-tuning config loads the OpenMMLab Swin-T pretraining checkpoint.

For example, start FCOS with the release weights, then resume from the first
epoch using the path printed by the checkpoint hook:

```bash
export GROKDET_BACKEND=jittor
python train.py configs/fcos/fcos_r50-caffe_fpn_gn-head_1x_coco.py --device cuda \
  --load-from /data/weights/fcos_r50_caffe_fpn_gn-head_1x_coco-821213aa.pth
python train.py configs/fcos/fcos_r50-caffe_fpn_gn-head_1x_coco.py --device cuda \
  --resume-from /path/to/run/epoch_1.pth
```

GrokDet saves the model, optimizer, learning-rate scheduler, training counters
and data-augmentation RNG state in its native Jittor checkpoint.

### Evaluate official COCO detector checkpoints

See [the inference experiments](experients/README.md) for the supported Faster R-CNN,
RetinaNet, FCOS, DINO and Grounding DINO releases, COCO val2017 data layout,
and the command to produce the six bbox AP metrics. The runner selects the
Jittor backend and loads the published detector weights on the CPU before
running inference on CUDA.
