<div align="center">

# GrokDet

### A Research Framework for Building and Advancing Visual Detection


[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![CUDA](https://img.shields.io/badge/CUDA-11.8%2B-76B900?logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)
[![Status](https://img.shields.io/badge/Status-Active%20Development-7B61FF)](https://github.com/GrokCV/GrokDet)
[![GitHub stars](https://img.shields.io/github/stars/GrokCV/GrokDet?style=flat&color=F7B32B)](https://github.com/GrokCV/GrokDet/stargazers)

[Overview](#overview) · [Highlights](#highlights) · [Architecture](#architecture) · [Research Hub](#grokcv-research-hub) · [Get Started](#getting-started) · [Roadmap](#roadmap)

</div>

---

## 👁️ Overview

**GrokDet** is a modular framework for visual detection research and engineering validation. It is designed to help researchers turn new architectures, training strategies, and task formulations into reliable experiments through an execution path that remains clear from configuration to evaluation.

The framework follows a configuration-driven workflow and brings object detection, instance segmentation, visual object tracking, and vision-language detection into one research environment. Model construction, data loading, optimization, training loops, hooks, evaluation, distributed execution, and checkpointing are organized as explicit parts of the system rather than hidden behind a single orchestration layer.

GrokDet is also the shared implementation platform for **GrokCV**. As the project evolves, methods developed by the group will be released here with consistent code organization, reproducible configurations, model weights, evaluation results, and citation information.

> [!IMPORTANT]
> GrokDet is not intended to be a static collection of existing detectors. Its central goal is to provide a readable, extensible, and research-oriented foundation on which new detection methods can be developed and maintained.

GrokDet was initially adapted from MMDetection and retains selected model and configuration assets. Its ongoing development, however, is centered on GrokDet's own explicit component system, lightweight runtime, and the research methods contributed by GrokCV.

## ✨ Highlights

| | Capability | What it means in GrokDet |
| :---: | :--- | :--- |
| 🧩 | **Explicit component system** | Models, datasets, transforms, and evaluators are organized through Explicit Catalogs. Supported components are visible, inspectable, and friendly to IDE navigation and static analysis. |
| 🔍 | **Transparent execution path** | The complete route from configuration parsing to training is exposed in `train.py`, making the framework easier to read, debug, and modify. |
| ⚙️ | **Lightweight runtime** | GrokDet owns the orchestration of epoch- and iteration-based training, validation, hooks, logging, distributed execution, and checkpoints. |
| 🧱 | **Composable experiments** | Python configurations combine models, data pipelines, optimization strategies, and runtime behavior into concise, reproducible experiments. |
| 🌐 | **Multiple vision tasks** | The repository covers detection, segmentation, tracking, and vision-language detection while leaving room for new task families. |
| 🚀 | **Research-first development** | New ideas can be integrated as reusable components, evaluated through shared infrastructure, and released as complete research projects. |

## 🏗️ Architecture

```mermaid
flowchart LR
    A[Experiment Config] --> B[train.py / test.py]
    B --> C[GrokDet Runtime]
    C --> D[Explicit Builders]
    D --> E[Component Catalog]
    E --> F[Models]
    E --> G[Datasets & Transforms]
    E --> H[Evaluation]
    C --> I[Hooks & Logging]
    C --> J[Checkpoint & Distributed]

    style A fill:#eef6ff,stroke:#1677ff,color:#102a43
    style B fill:#e6fffb,stroke:#13c2c2,color:#102a43
    style C fill:#fff7e6,stroke:#fa8c16,color:#102a43
    style E fill:#f9f0ff,stroke:#722ed1,color:#102a43
```

The main execution path is intentionally compact:

```text
experiment config
  └── train.py / test.py
      ├── runtime                 # loops, hooks, state, logging, checkpoints
      ├── utils.builder           # domain-specific construction entry points
      ├── utils.explicit_catalogs # explicit and inspectable component catalogs
      ├── models                  # detection, segmentation, tracking, V-L models
      ├── datasets                # datasets, samplers, and transformations
      └── evaluation              # evaluators, metrics, and functional utilities
```

### Design principles

- **Readable:** where a component comes from and how it is constructed should be easy to trace.
- **Debuggable:** training and testing should be possible to follow step by step.
- **Extensible:** a new method should fit naturally into the component and configuration system.
- **Maintainable:** runtime logic, research models, data assets, and low-level operators should have clear boundaries.
- **Reproducible:** a released method should include enough configuration and evaluation context to be rebuilt and verified.

| Module | Responsibility |
| :--- | :--- |
| `train.py` | End-to-end training entry and experiment orchestration |
| `test.py` | Model testing, evaluation, prediction export, and visualization |
| `runtime/` | Training and validation loops, hooks, logging, distributed execution, and checkpoints |
| `utils/` | Explicit component catalogs and domain-specific builders |
| `models/` | Detectors, backbones, necks, heads, losses, trackers, and task modules |
| `datasets/` | Datasets, transforms, samplers, and data utilities |
| `evaluation/` | Evaluators, metrics, and evaluation utilities |
| `configs/` | Reproducible model and experiment configurations |

A detailed account of the current implementation and its capability boundaries is available in the [framework analysis](docs/grokdet_framework_analysis.md).

## 🔬 GrokCV Research Hub

GrokDet will serve as the common home for research produced by GrokCV. New methods will be added through a consistent release format rather than as isolated code drops.

| Method | Task | Paper | Configs | Weights | Status |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Coming Soon** | Detection | — | — | — | 🚧 In development |

A complete method release is expected to provide:

- a concise explanation of the method and its main design choices;
- reproducible training and evaluation configurations;
- results on the primary benchmarks used in the paper;
- pretrained weights and practical inference examples;
- citation information and a visible update history.

## 🧭 Scope

The repository currently contains model and configuration assets across several visual detection tasks.

| Area | Representative models and capabilities |
| :--- | :--- |
| **Object detection** | Faster R-CNN, Cascade R-CNN, RetinaNet, FCOS, ATSS, TOOD, RTMDet, YOLOX, DETR, DINO, and more |
| **Instance and panoptic segmentation** | Mask R-CNN, Cascade Mask R-CNN, SOLO, SOLOv2, CondInst, Mask2Former, and more |
| **Visual object tracking** | SORT, DeepSORT, StrongSORT, ByteTrack, OC-SORT, QDTrack, and more |
| **Vision-language detection** | GLIP, Grounding DINO, and related components |
| **Training infrastructure** | Single- and multi-GPU execution, epoch/iteration loops, evaluation, hooks, logging, and checkpoint recovery |

> [!NOTE]
> GrokDet is being migrated and validated continuously. The presence of a configuration in the repository does not necessarily mean that it has completed full regression testing against the current runtime. Run a construction check and a small-scale training experiment before committing to a large run.

## 🚀 Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/GrokCV/GrokDet.git
cd GrokDet
```

### 2. Create an environment

Python 3.12 is recommended for the example setup:

```bash
conda create -n grokdet python=3.12 -y
conda activate grokdet
```

### 3. Install PyTorch

Choose a PyTorch build that matches your CUDA environment. For CUDA 11.8:

```bash
pip install torch==2.7.1 torchvision==0.22.1 \
  --index-url https://download.pytorch.org/whl/cu118
```

For CUDA 12.8:

```bash
pip install torch torchvision torchaudio \
  --index-url https://download.pytorch.org/whl/cu128
```

### 4. Install dependencies and build GrokDet

```bash
pip install scipy pyyaml opencv-python pycocotools tqdm matplotlib \
  future tensorboard rich termcolor addict yapf shapely terminaltables \
  fairscale jsonlines nltk pycocoevalcap transformers seaborn lap \
  motmetrics scikit-image ninja

pip install -v -e . --no-build-isolation
```

The final command compiles the C++/CUDA operators included in the repository. Make sure the CUDA Toolkit, PyTorch CUDA build, and compiler are mutually compatible.

### 5. Prepare data

Configurations use COCO-style datasets by default:

```text
data/coco/
├── annotations/
├── train2017/
└── val2017/
```

The COCO 2017 download helper is available at `tools/download_coco2017.sh`. Update `data_root` in the selected configuration when using another location.

## 🏋️ Training

Single-GPU training:

```bash
python train.py configs/faster_rcnn/faster-rcnn_r50_fpn_1x_coco.py \
  --device cuda:0 \
  --work-dir work_dirs/faster_rcnn_r50
```

Multi-GPU training:

```bash
torchrun --nproc_per_node=4 train.py CONFIG.py --launcher pytorch
```

Continue an interrupted experiment or initialize a new one from pretrained weights:

```bash
python train.py CONFIG.py --resume-from CHECKPOINT.pth
python train.py CONFIG.py --load-from PRETRAINED.pth
```

## 🧪 Testing and Evaluation

```bash
# Evaluate a checkpoint
python test.py CONFIG.py CHECKPOINT.pth --device cuda:0

# Export predictions
python test.py CONFIG.py CHECKPOINT.pth --out predictions.pkl

# Render predictions
python test.py CONFIG.py CHECKPOINT.pth --show-dir work_dirs/visualizations
```

To inspect configuration health in bulk:

```bash
python tools/check_all_configs.py \
  --progress-interval 100 \
  --output-json work_dirs/config_health_report.json
```

## 🧩 Extending GrokDet

GrokDet encourages methods to be expressed as composable components and assembled through configurations.

1. Implement the component in the appropriate package, such as `models/backbones/` or `models/detectors/`.
2. Import it explicitly from the package's `__init__.py` and add it to `__all__`.
3. Register a new component category in `utils/explicit_catalogs.py` when necessary.
4. Add a reproducible experiment configuration under `configs/`.
5. Validate construction, one training step, evaluation, and checkpoint recovery.

```python
# models/backbones/__init__.py
from .my_backbone import MyBackbone

__all__ = [
    # ...
    'MyBackbone',
]
```

The component can then be selected directly from a configuration:

```python
model = dict(
    type='FasterRCNN',
    backbone=dict(
        type='MyBackbone',
        # ...
    ),
    # ...
)
```

## 🤝 Contributing

Bug reports, documentation improvements, configuration updates and fixes are welcome. To keep GrokDet maintainable, a contribution should include clear component exports, a reproducible configuration, a minimal runnable example, appropriate tests, and notes about environment compatibility.

Please open an [issue](https://github.com/GrokCV/GrokDet/issues) to discuss problems or substantial changes.

## 🙏 Acknowledgements

GrokDet's early implementation was adapted from [MMDetection](https://github.com/open-mmlab/mmdetection) and reuses selected low-level capabilities from [MMCV](https://github.com/open-mmlab/mmcv) and [MMEngine](https://github.com/open-mmlab/mmengine). We thank the contributors to these projects and to the broader open-source computer vision community.

## 📄 License

Except where otherwise noted, GrokDet is released under the [Apache License 2.0](LICENSE). The project contains substantially modified material derived from MMDetection, MMCV, and MMEngine. Original copyright and attribution notices remain applicable.

Some vendored MMCV operations are governed by separate NVIDIA terms and are not relicensed under Apache-2.0. See [NOTICE](NOTICE) and [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) for attribution, exceptions, and third-party licensing details. Dataset, model-weight, and external-asset licenses must be considered separately.

---

<div align="center">

**Grok the model. Detect the world.**

If GrokDet supports your research, consider giving the project a ⭐ and following its future releases.

</div>
