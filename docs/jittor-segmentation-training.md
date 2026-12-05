# Jittor 分割训练与推理说明

GrokDet 的 Jittor 后端支持 **YOLACT**、**Mask R-CNN** 和 **Panoptic FPN** 的训练与推理，与检测模型共享同一套 `models_jt/` 模块与 `train.py` / `test.py` 入口。

## 模块与实现说明

| 位置 | 用途 |
|---|---|
| `models_jt/ops/boxes.py`、`models_jt/ops/roi_align.py` | 统一的 Anchor 生成、框编解码、MaxIoU 分配、采样器与原生 C++/CUDA `RoIAlign` 算子 |
| `models_jt/losses/segmentation_training.py` | 实例掩码目标、概率 BCE（对齐 PyTorch 饱和前反向行为）、YOLACT 原型及辅助分割损失、两阶段与 Panoptic FPN 语义损失 |
| `models_jt/detectors/{two_stage,mask_rcnn,panoptic_fpn,yolact}.py` | 统一的两阶段与单阶段检测/分割框架，支持 `loss`、`predict`、`tensor` 模式 |
| `models_jt/dense_heads/{rpn_head,yolact_head,yolact_protonet}.py`、`models_jt/roi_heads/standard_roi_head.py`、`models_jt/seg_heads/panoptic_fpn_head.py` | 与 PyTorch 同构的各分支头实现 |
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

> Jittor 周期保存的完整检查点后缀沿用 `.pth`（内部为包含模型、优化器、调度器、消息记录及数据 RNG 状态的 pickle 文件，不能用 `torch.load` 读取）；纯模型转换产物通常使用 `.pkl`。当前 Jittor 后端限单进程、FP32、无梯度累积训练。
