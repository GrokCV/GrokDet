# Jittor 分割训练与推理说明

GrokDet 的 Jittor 后端支持 **YOLACT**、**Mask R-CNN** 和 **Panoptic FPN** 的训练与推理，与检测模型共享同一套 `models_jt/` 模块与 `train.py` / `test.py` 入口。

## 模块与实现说明

| 位置 | 用途 |
|---|---|
| `models_jt/task_modules/{prior_generators,coders,assigners,samplers}/` 与 `models_jt/ops/roi_align.py` | 与 PyTorch 同构的 `AnchorGenerator`、`DeltaXYWHBBoxCoder`、`MaxIoUAssigner`、`RandomSampler`/`PseudoSampler` 与原生 C++/CUDA `RoIAlign` 算子 |
| `models_jt/losses/{l1_loss,cross_entropy_loss,focal_loss,iou_loss}.py` | 基于 `jittor.nn` 原生算子的 L1 / SmoothL1 / CrossEntropy / Focal / IoU 损失模块，由各 Head 直接组合调用 |
| `models_jt/detectors/{two_stage,mask_rcnn,panoptic_fpn,yolact}.py` | 统一的两阶段与单阶段检测/分割框架，训练损失下沉回各分支 Head，支持 `loss`、`predict`、`tensor` 模式 |
| `models_jt/dense_heads/{rpn_head,yolact_head,yolact_protonet}.py`、`models_jt/roi_heads/{bbox_heads,mask_heads,roi_extractors,standard_roi_head}`、`models_jt/seg_heads/{panoptic_fpn_head,panoptic_fusion_heads}` | 与 PyTorch 目录分层和参数命名对齐的各分支头实现，各自负责 `loss` 与 `predict` |
| `datasets/numpy_transforms.py` | 全景与实例标注加载、图片和掩码同步缩放/翻转/裁剪 |
| `models_jt/data_preprocessors/data_preprocessor.py` | 训练掩码与语义标签填充 |
| `models_jt/backbones/resnet.py` | 支持 `frozen_stages` 与 `norm_eval`（仅冻结 BN 统计，不误停仿射参数梯度） |
| `runtime/loops.py` | 迭代式恢复时跳过本伪轮已读取的 batch |

> **说明**：YOLACT 辅助分割目标沿用当前 GrokDet PyTorch 实现中的 `label - 1` 约定以保持双后端一致。

## 权重转换

如已有 PyTorch / MMDetection 分割权重，使用统一的 `tools/convert_checkpoint.py` 离线转换：

```bash
# 1) PyTorch 环境导出 .npz
python -m tools.convert_checkpoint export \
  /path/to/mask_rcnn_torch.pth /tmp/mask_rcnn.npz

# 2) Jittor 环境映射并校验写出 .pkl
GROKDET_BACKEND=jittor python -m tools.convert_checkpoint convert \
  /tmp/mask_rcnn.npz /path/to/mask_rcnn_jittor.pkl \
  --config configs/mask_rcnn/mask-rcnn_r50_fpn_1x_coco.py
```

## 训练、恢复与评测

Panoptic FPN 需额外安装 `panopticapi`。统一通过根目录 `train.py` 与 `test.py` 启动：

```bash
export GROKDET_BACKEND=jittor

# 训练（将配置替换为 yolact / mask_rcnn / panoptic_fpn）
python train.py configs/mask_rcnn/mask-rcnn_r50_fpn_1x_coco.py --device cuda

# 断点恢复
python train.py configs/mask_rcnn/mask-rcnn_r50_fpn_1x_coco.py \
  --device cuda --resume-from work_dirs/mask-rcnn_r50_fpn_1x_coco/epoch_1.pth

# 评测
python test.py configs/mask_rcnn/mask-rcnn_r50_fpn_1x_coco.py \
  /path/to/mask_rcnn_jittor.pkl --device cuda
```

> Jittor 周期保存的完整检查点使用原生 `jt.save` 写出（兼容 `.pth`/`.pkl` 后缀），`load_checkpoint` 可通过原生 `jt.load` 直接读取对齐键名的 PyTorch `.pth` 权重或 Jittor `.pkl`/`.pth` 检查点。支持多进程 DataLoader（`jittor.dataset.Dataset`）、梯度累积、原生 `AmpOptimWrapper`（`jt.flags.amp_level`）以及 MPI 分布式训练（`mpirun`）。
