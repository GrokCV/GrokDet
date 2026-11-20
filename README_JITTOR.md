# GrokDet Jittor setup

### 1. Create a Conda environment

```bash
conda create -n grokdet-jittor python=3.10 -y
conda activate grokdet-jittor
```

### 2. Install Jittor and dependencies

On Linux, Jittor uses a C++ compiler on first import. Make sure `g++` is available. For NVIDIA GPU support, see the [Jittor CUDA setup](https://github.com/Jittor/jittor#optional-step-4-enable-cuda).

```bash
pip install jittor numpy opencv-python scipy pyyaml pycocotools tqdm matplotlib shapely addict rich termcolor terminaltables yapf

python -m jittor.test.test_cuda 
```

### 3. Enjoy

If both PyTorch and Jittor are installed, GrokDet defaults to PyTorch. Run `export GROKDET_BACKEND=jittor` before the check to select Jittor.
