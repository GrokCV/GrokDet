# Jittor 分割训练：实现、运行与验证范围

本说明对应 `jittor-segmentation-training` 分支。该分支在已有 Jittor 推理实现上，增加 YOLACT、Mask R-CNN 和 Panoptic FPN 的训练路径；训练仍从仓库根目录通过 `train.py` 启动。

## 本次补充的代码

| 位置 | 用途 |
|---|---|
| `models_jt/losses/segmentation_training.py` | MaxIoU 框分配、随机或伪采样、框编码、分类与回归损失、实例掩码目标、YOLACT 原型及辅助分割损失、Panoptic FPN 语义损失 |
| `models_jt/detectors/{yolact,mask_rcnn,panoptic_fpn}.py` | 接入正常 `loss` 模式，沿用已有特征提取和预测路径 |
| `models_jt/dense_heads/`、`roi_heads/standard_roi_head.py`、`seg_heads/panoptic_fpn_head.py` | 保存训练所需的损失设置、采样数量和类别参数 |
| `datasets/numpy_transforms.py` | 全景标注加载、图片和掩码同步缩放与翻转；框缩放保持 float32，与 PyTorch 数据路径对齐 |
| `models_jt/data_preprocessors/data_preprocessor.py` | 训练掩码与语义标签的填充，以及每张图片的填充尺寸 |
| `models_jt/backbones/resnet.py` | 冻结指定阶段；`norm_eval` 只冻结 BN 统计，不误停仍应训练的 BN 仿射参数梯度 |
| `runtime/loops.py` | 迭代式恢复时跳过本伪轮已经读取的 batch，防止从该轮第一张图片重新开始 |
| `tools/training_audit.py` | 在优化器更新前采集梯度，记录参数变化、损失、耗时，并比较恢复状态 |
| `evaluation/metrics/segmentation_smoke_metric.py` | 只检查预测输出图片数，不计算 AP 或 PQ |

概率 BCE 的前向饱和值和反向分母按 PyTorch 的行为实现，避免对裁剪后概率简单加 epsilon 引入不同的损失和梯度。ROI 掩码目标使用与参考路径一致的对齐、自适应平均采样和二值化阈值。YOLACT 辅助分割目标保留当前 GrokDet PyTorch 实现中的 `label - 1` 约定，以便比较两个后端；这并不构成对该历史约定的独立正确性结论。

## 实验设置

本轮是训练路径的短程工程验证。每个模型使用 COCO train2017 的固定 32 张真实图片和标注，从此前独立训练的完整模型权重初始化；Jittor 使用这些权重的转换副本。三个模型各在 PyTorch 和 Jittor 运行 200 次更新，再由完整检查点恢复并继续 5 次更新。

| 项目 | YOLACT | Mask R-CNN | Panoptic FPN |
|---|---:|---:|---:|
| 输入 | 550 × 550 | 640 × 640 | 640 × 640 |
| 单卡 batch | 1 | 1 | 1 |
| 优化器 | SGD，momentum 0.9 | 同左 | 同左 |
| 初始学习率 | 0.0001 | 0.001 | 0.001 |
| weight decay | 0.0005 | 0.0001 | 0.0001 |
| 学习率节点 | 第 150 次更新附近降至十分之一，实际时点见逐步记录 | 同左 | 同左 |
| 精度与随机种子 | FP32；2026；两端关闭 TF32 | 同左 | 同左 |

训练数据顺序固定，不使用随机增强。两个后端的随机采样器使用各自的随机数实现，不能据相同种子要求抽到相同的 ROI 或掩码子集。训练末尾各预测 2 张训练图片，仅检查完整调用链及输出数量；这些数据不是独立精度验证集。

当前 GPU 验证使用 Linux、单张 RTX 3090 24 GB。PyTorch 环境为 Python 3.12、PyTorch 2.8.0+cu128；Jittor 环境为 Python 3.10.22、Jittor 1.3.9.14、NumPy 1.26.4、CUDA 12.2.140。完整软件清单和自测日志随实验归档保留。

## 生成和启动配置

先从本轮归档复制固定子集。归档同时保留了原始数据准备脚本和下载来源；本次已下载的子集可直接复用。准备以下目录：

```text
DATA/
  train2017/*.jpg
  annotations/instances_train32.json
  annotations/panoptic_train32.json
  annotations/panoptic_train2017/*.png
WEIGHTS/
  yolact-torch.pth                 yolact-last-jittor.pkl
  mask-rcnn-torch.pth              jittor-last.pkl
  panoptic-torch.pth               panoptic-jittor.pkl
```

从仓库根目录，用 PyTorch 环境生成两端的匹配配置；数据和权重根目录按实际路径传入，脚本不绑定本次云机路径：

```bash
GROKDET_BACKEND=pytorch python -m tools.make_segmentation_training_configs \
  --data-root /absolute/path/DATA --weights-root /absolute/path/WEIGHTS
```

每个后端生成三份 `*_train_smoke.py` 和三份 `*_train_resume.py`，放在 `configs/experiments/{pytorch,jittor}/`。前者严格加载初始化权重并运行 200 步，后者由命令指定完整检查点，最大迭代数为 205。配置目录在该仓库的本地忽略清单中，因此交付和同步时必须另带配置文件。

Jittor 环境需安装 `panopticapi`。设置已通过 GPU 自测的工具链后启动：

```bash
export GROKDET_BACKEND=jittor NVIDIA_TF32_OVERRIDE=0 JITTOR_HOME=/root
cuda=/root/.cache/jittor/jtcuda/cuda12.2_cudnn8_linux
export nvcc_path="$cuda/bin/nvcc" LD_LIBRARY_PATH="$cuda/lib64:$cuda/lib/"
export use_mkl=0 use_cutt=0 use_cutlass=0
python train.py configs/experiments/jittor/yolact_train_smoke.py --device cuda:0
```

将模型名改为 `mask_rcnn` 或 `panoptic_fpn` 可运行其余两项。运行 PyTorch 对照时切换到 PyTorch 环境和相应配置，设置 `GROKDET_BACKEND=pytorch`。初次运行会编译算子，不能将初次编译时间直接当作稳定训练耗时。

## 恢复与检查

训练日志中的实际运行目录保存 `last_checkpoint` 指针和完整 `iter_200.pth`。先确认该次进程已结束，再将检查点路径传给相应恢复配置：

```bash
python train.py configs/experiments/jittor/yolact_train_resume.py \
  --device cuda:0 --resume-from /actual/run/directory/iter_200.pth
```

虽然 Jittor 的周期检查点后缀沿用 `.pth`，内容是 Jittor 后端保存的 pickle，不能用 `torch.load` 读取。最终导出的纯 Jittor 模型使用 `.pkl`。纯模型只适合加载参数；继续训练必须使用包含优化器、调度器、消息记录和计数的完整周期检查点。

每次成功运行保留以下证据：

- `vis_data/config.py`、`train.log`、`vis_data/scalars.json`：实际配置及训练、预测输出。
- `training-audit.jsonl`：每一步的图片 ID、损失、学习率和同步后的耗时。
- `gradient-audit.json`：抽样训练步的梯度有限性、非零数量和关键参数变化。
- `resume-audit.json`：恢复后模型、优化器、调度器、消息记录及计数是否与检查点一致。
- `training-summary.json`：完成步数、损失、稳定阶段耗时及主要分支检查。
- `last.pth` 或 `last.pkl`、`last.json`：恢复至第 205 步后的纯模型和来源、大小、哈希。

原样保留失败尝试的独立控制台日志。工程验证没有按 AP/PQ 选择最佳模型，因此最终模型不命名为精度最佳模型。

## 对照工具和结论边界

`tools.check_segmentation_training_targets` 在 PyTorch 环境导出参考，在 Jittor 环境检查框分配、框编码、ROI 掩码目标，以及概率 BCE、SmoothL1 的数值和梯度。`tools.check_segmentation_training_data` 对三个模型各 32 张图片的实际变换结果逐项核对。

本次通过的恢复检查覆盖状态和下一张图片的位置，不保证随机数状态及中断前后逐位一致的训练轨迹。当前 Jittor 后端仍限单进程、FP32、无梯度累积。本轮结果仅覆盖这三个模型和记录的配置，不代表其他算法或原始全量训练配置已经通过。

32 图损失下降、梯度和更新检查、两图预测数量均不能填入 COCO AP/PQ 对照表。独立全量训练、完整验证集精度和其他后端能力需另行验证。
