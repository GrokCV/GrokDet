# GrokDet Jittor 后端使用与模型指南

GrokDet 的 Jittor 后端在 `models_jt/` 中与 PyTorch 后端（`models/`）保持一致的目录分层与显式构建方式，并共享同一套配置文件与 `train.py` / `test.py` 入口。环境安装、算法总表与通用命令见 [README_JITTOR.md](../README_JITTOR.md)。

## 1. 模块布局与运行时特性

- **目录分层**：`models_jt/` 与 `models/` 一一对应，涵盖 `backbones`、`necks`、`dense_heads`、`roi_heads`、`seg_heads`、`language_models`、`layers`、`losses`、`ops`、`task_modules`、`detectors`、`mot`、`trackers`、`reid`、`data_preprocessors`。
- **运行时能力**：支持 `jittor.dataset.Dataset` 多进程加载、`accumulative_counts` 梯度累积、`AmpOptimWrapper`（映射 `jt.flags.amp_level`）、`mpirun` MPI 分布式训练，以及迭代/周期粒度的断点恢复（完整恢复模型、优化器、调度器、计数与数据 RNG 状态）。
- **权重与检查点**：周期检查点由原生 `jt.save` 写出（兼容 `.pth`/`.pkl` 后缀）；`load_checkpoint` 可通过 `jt.load` 直接读取键名对齐的 PyTorch `.pth` 权重或 Jittor `.pkl`/`.pth` 检查点，也可使用 `tools/convert_checkpoint.py` 完成离线导出与形状校验。

---

## 2. 目标检测

支持 **FCOS**、**RetinaNet**、**Faster R-CNN**、**DINO** 与 **Grounding DINO** 的训练与 COCO 评测。

### 参考配置与官方权重

| 模型 | 参考配置 | MMDetection 官方参考权重 |
| --- | --- | --- |
| FCOS | `configs/fcos/fcos_r50-caffe_fpn_gn-head_1x_coco.py` | [Caffe R50-FPN GN 1×](https://download.openmmlab.com/mmdetection/v2.0/fcos/fcos_r50_caffe_fpn_gn-head_1x_coco/fcos_r50_caffe_fpn_gn-head_1x_coco-821213aa.pth) |
| RetinaNet | `configs/retinanet/retinanet_r50_fpn_1x_coco.py` | [R50-FPN 1×](https://download.openmmlab.com/mmdetection/v2.0/retinanet/retinanet_r50_fpn_1x_coco/retinanet_r50_fpn_1x_coco_20200130-c2398f9e.pth) |
| Faster R-CNN | `configs/faster_rcnn/faster-rcnn_r50_fpn_1x_coco.py` | [R50-FPN 1×](https://download.openmmlab.com/mmdetection/v2.0/faster_rcnn/faster_rcnn_r50_fpn_1x_coco/faster_rcnn_r50_fpn_1x_coco_20200130-047c8118.pth) |
| DINO | `configs/dino/dino-4scale_r50_8xb2-12e_coco.py` | [四尺度 R50 12e](https://download.openmmlab.com/mmdetection/v3.0/dino/dino-4scale_r50_8xb2-12e_coco/dino-4scale_r50_8xb2-12e_coco_20221202_182705-55b2bba2.pth) |
| Grounding DINO | `configs/grounding_dino/grounding_dino_swin-t_finetune_16xb2_1x_coco.py` | [Swin-T COCO 微调](https://download.openmmlab.com/mmdetection/v3.0/grounding_dino/grounding_dino_swin-t_finetune_16xb2_1x_coco/grounding_dino_swin-t_finetune_16xb2_1x_coco_20230921_152544-5f234b20.pth) / [Swin-T OGC 预训练](https://download.openmmlab.com/mmdetection/v3.0/grounding_dino/groundingdino_swint_ogc_mmdet-822d7e9d.pth) |

### 使用与调优说明

- **Grounding DINO 词表与部分权重**：需要本地 `bert-base-uncased/vocab.txt`（通过 `model.language_model.name` 或环境变量 `GROKDET_BERT_VOCAB` 指定）。转换 OGC 预训练权重时需加 `--allow-missing`（忽略 COCO 微调阶段新增的 `dn_query_generator.label_embedding.weight` 与 `cls_branches.*.log_scale`）。
- **批量前向**：DINO 与 Grounding DINO 已支持带 `padding_mask` 与 `valid_ratios` 的批量前向。
- **跨框架数值对齐**：在 NVIDIA Ampere 及以上架构 GPU 上与 PyTorch 对齐 FP32 数值时，建议启动前设置 `NVIDIA_TF32_OVERRIDE=0`。
- **大模型显存优化**（如 Grounding DINO）：
  - 启动前设置 `use_temp_allocator=0` 允许临时张量共享显存池；
  - 在 `env_cfg` 中设置 `cudnn_workspace_ratio=0` 限制 cuDNN 临时工作区；
  - 在 `optim_wrapper.clip_grad` 中启用 `per_tensor=True`（逐张量 L2 归约，避免拼接全模型梯度导致峰值显存翻倍）。

---

## 3. 实例与全景分割

支持 **YOLACT**、**Mask R-CNN** 与 **Panoptic FPN** 的训练与评测，统一使用 `train.py` / `test.py` 及 `tools/convert_checkpoint.py`。

### 使用说明

- **额外依赖**：Panoptic FPN 评测需安装 `panopticapi`。
- **关键实现细节**：
  - `datasets/numpy_transforms.py` 与 `models_jt/data_preprocessors/data_preprocessor.py` 支持实例掩码与全景语义标注的同步变换及填充。
  - `models_jt/backbones/resnet.py` 支持 `frozen_stages` 与 `norm_eval`（仅冻结 BN 统计量，保留仿射参数梯度）。
  - YOLACT 辅助分割目标沿用 GrokDet PyTorch 实现中的 `label - 1` 约定，以保持双后端一致。

---

## 4. 多目标跟踪（MOT17）

支持 **SORT**、**DeepSORT**（含原生 Jittor ResNet50 ReID 特征提取与批量 `grid_sample` 裁剪）与 **ByteTrack** 的跟踪推理，入口配置位于 `configs/mot17_jittor/{sort,deepsort,bytetrack}_replay.py`。

### 依赖与当前边界

```bash
pip install motmetrics lap scikit-learn pytest
```

- **支持范围**：当前配置使用 `detector=None`，采用检测框回放模式（向每帧 `DetDataSample.pred_instances` 注入原图 `xyxy` 检测结果），验证范围为跟踪与 ReID 推理；端到端检测+跟踪与 YOLOX 尚未纳入验证，ReID 暂不包含训练分支与损失。
- **实现说明**：IoU 与距离计算在 Jittor 中执行，卡尔曼滤波与线性分配（SORT 使用 `motmetrics`，ByteTrack 使用 `lap.lapjv`）保留在 CPU NumPy/SciPy，不依赖 PyTorch。
- **输入约定**：每段视频首帧 `frame_id=0` 以重置轨迹；`scale_factor` 将原图坐标映射至输入图；DeepSORT 需传入真实 BGR `uint8` 帧，可通过 `cfg.model.reid.init_cfg.checkpoint` 指定 OpenMMLab `.pth` 或转换后的 Jittor `.pkl` ReID 权重。

### 最小推理示例

```python
import jittor as jt
import numpy as np
from mmengine.config import Config
from mmengine.structures import InstanceData
from structures import DetDataSample, TrackDataSample
from utils.builder import build_model

jt.flags.use_cuda = 1
cfg = Config.fromfile('configs/mot17_jittor/sort_replay.py')
model = build_model(cfg.model)
model.init_weights()
model.eval()

frame = DetDataSample(metainfo=dict(
    frame_id=0, img_shape=(480, 640), ori_shape=(480, 640), scale_factor=(1., 1.)))
frame.pred_instances = InstanceData(
    bboxes=jt.array([[10., 20., 60., 140.]]),
    scores=jt.array([0.9]), labels=jt.array([0]).int64())
video = TrackDataSample()
video.video_data_samples = [frame]

# Raw BGR uint8, shape (T, C, H, W); DeepSORT 需传入实际缩放后的图像帧
image = np.zeros((1, 3, 480, 640), dtype=np.uint8)
with jt.no_grad():
    result = model.test_step(dict(inputs=[image], data_samples=[video]))
print(result[0][0].pred_track_instances.instances_id.numpy())
```

### 回归测试

无需模型权重、MOT17 数据集或 PyTorch（裁剪参考数据见 [tests/fixtures/README.md](../tests/fixtures/README.md)）：

```bash
export GROKDET_BACKEND=jittor
# CPU
python -m pytest -q tests/test_jittor_mot.py
# CUDA
python -c 'import jittor as jt; jt.flags.use_cuda = 1; import pytest; raise SystemExit(pytest.main(["-q", "tests/test_jittor_mot.py"]))'
```

### MOT17 half-val 评测记录

测试环境：2026-12-05，RTX 3090，Python 3.10，Jittor 1.3.11.0，CUDA 11.2 / cuDNN 8。MOT17 half-val（7 段视频、2,652 帧，每段从 `seqLength // 2 + 2` 开始），使用 OpenMMLab 预训练权重与相同输入检测框，TrackEval（pedestrian，开启预处理）评测。

与 MMDetection v3.3.0 及 GrokDet PyTorch 后端（PyTorch 2.1.2+cu118）对照，三套实现的轨迹框、分数与 ID 逐帧零差异，评测指标完全一致：

| 算法 | HOTA (%) | MOTA (%) | IDF1 (%) | IDSW（7 段合计） |
| --- | ---: | ---: | ---: | ---: |
| SORT | 51.950 | 62.015 | 57.819 | 1950 |
| DeepSORT | 56.987 | 63.715 | 69.581 | 1092 |
| ByteTrack | 67.508 | 78.525 | 78.680 | 221 |

ReID embedding 与 PyTorch 对照最大绝对误差 `9.498e-5`、平均绝对误差 `1.364e-5`（全部 273 项权重加载一致，转换为 Jittor `.pkl` 重载逐值一致）。完整评测数据、权重与运行产物保存在外部实验目录中。
