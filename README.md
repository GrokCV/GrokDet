# GrokDet

这是一个目标检测框架，保留了 MMDetection 的核心模型与配置风格，并在本仓库内集成了 MMCV / MMEngine 兼容实现。


## 1. Clone 仓库

```bash
git clone https://github.com/GrokCV/GrokDet.git
```

## 2. 创建 Python 环境

```bash
conda create -n GrokDet python=3.12 -y
```

## 3. 安装 PyTorch

```bash
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
```

也可以根据需要选择 PyTorch 和 CUDA 版本，实测 CUDA 12.8 RTX4090 PyTorch 2.11 能稳定运行。

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
```

## 4. 安装运行依赖

```bash
pip install scipy pyyaml opencv-python pycocotools tqdm matplotlib  future tensorboard rich termcolor addict yapf shapely terminaltables fairscale jsonlines nltk pycocoevalcap transformers seaborn lap motmetrics scikit-image
```

## 5. 编译与安装本仓库

本仓库根目录的 setup.py 会编译 mmcv 算子扩展（需要约十分钟），这是部分检测模型正常训练/推理所需。可能需要根据实际情况调整编译器的版本和 CUDA 版本。

```bash
# 推荐：编译并以开发模式安装
pip install ninja
pip install -v -e . --no-build-isolation
```

## 6. 数据准备

仓库内默认配置使用 COCO 风格标注，configs 保留 MMDetection 风格。


## 7. 启动训练

```bash
python train.py <configs>
```

