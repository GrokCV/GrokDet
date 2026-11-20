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
