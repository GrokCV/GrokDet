# Jittor 目标检测：支持模型、权重转换与运行说明

GrokDet 的 Jittor 后端在 `models_jt/` 中与 PyTorch 后端（`models/`）保持一致的目录与模块分层（`backbones`、`necks`、`dense_heads`、`roi_heads`、`layers`、`language_models`、`losses`、`detectors`），并共享相同的配置文件与训练/评测入口（`train.py`、`test.py`）。

## 支持的检测模型

| 模型 | 参考配置 | MMDetection 官方参考权重 |
|---|---|---|
| FCOS | `configs/fcos/fcos_r50-caffe_fpn_gn-head_1x_coco.py` | [Caffe R50-FPN GN 1×](https://download.openmmlab.com/mmdetection/v2.0/fcos/fcos_r50_caffe_fpn_gn-head_1x_coco/fcos_r50_caffe_fpn_gn-head_1x_coco-821213aa.pth) |
| RetinaNet | `configs/retinanet/retinanet_r50_fpn_1x_coco.py` | [R50-FPN 1×](https://download.openmmlab.com/mmdetection/v2.0/retinanet/retinanet_r50_fpn_1x_coco/retinanet_r50_fpn_1x_coco_20200130-c2398f9e.pth) |
| Faster R-CNN | `configs/faster_rcnn/faster-rcnn_r50_fpn_1x_coco.py` | [R50-FPN 1×](https://download.openmmlab.com/mmdetection/v2.0/faster_rcnn/faster_rcnn_r50_fpn_1x_coco/faster_rcnn_r50_fpn_1x_coco_20200130-047c8118.pth) |
| DINO | `configs/dino/dino-4scale_r50_8xb2-12e_coco.py` | [四尺度 R50 12e](https://download.openmmlab.com/mmdetection/v3.0/dino/dino-4scale_r50_8xb2-12e_coco/dino-4scale_r50_8xb2-12e_coco_20221202_182705-55b2bba2.pth) |
| Grounding DINO | `configs/grounding_dino/grounding_dino_swin-t_finetune_16xb2_1x_coco.py` | [Swin-T COCO 微调](https://download.openmmlab.com/mmdetection/v3.0/grounding_dino/grounding_dino_swin-t_finetune_16xb2_1x_coco/grounding_dino_swin-t_finetune_16xb2_1x_coco_20230921_152544-5f234b20.pth) / [Swin-T OGC 预训练](https://download.openmmlab.com/mmdetection/v3.0/grounding_dino/groundingdino_swint_ogc_mmdet-822d7e9d.pth) |

> **说明**：Grounding DINO 需要 `bert-base-uncased` 的词表 `vocab.txt`。请将本地路径配置在 `model.language_model.name` 或通过环境变量 `GROKDET_BERT_VOCAB=/path/to/bert-base-uncased/vocab.txt` 指定。

## 将 PyTorch / MMDetection 权重转换为 Jittor 格式

Jittor 运行时不依赖 PyTorch。如需加载 PyTorch / MMDetection `.pth` 权重，先用 `tools/convert_checkpoint.py` 完成两步离线转换：

```bash
# 1) 在 PyTorch 环境中将 .pth 导出为无框架依赖的 .npz
python -m tools.convert_checkpoint export \
  /path/to/mmdet_model.pth /tmp/model.npz

# 2) 在 Jittor 环境中按模型配置映射参数名、校验形状并写出 .pkl
GROKDET_BACKEND=jittor python -m tools.convert_checkpoint convert \
  /tmp/model.npz /path/to/jittor_model.pkl \
  --config configs/fcos/fcos_r50-caffe_fpn_gn-head_1x_coco.py
```

对于 Grounding DINO 的 OGC 预训练权重（缺少 COCO 微调阶段新增的 `dn_query_generator.label_embedding.weight` 与 `cls_branches.*.log_scale`），转换时加上 `--allow-missing` 即可。

## 训练、断点恢复与评测

确保 COCO 数据目录下包含 `train2017/`、`val2017/` 与 `annotations/instances_*.json`。

```bash
export GROKDET_BACKEND=jittor

# 评测（COCO val2017）
python test.py configs/fcos/fcos_r50-caffe_fpn_gn-head_1x_coco.py \
  /path/to/fcos_jittor.pkl --device cuda

# 从转换后的权重启动训练
python train.py configs/fcos/fcos_r50-caffe_fpn_gn-head_1x_coco.py \
  --device cuda --load-from /path/to/fcos_jittor.pkl

# 从周期检查点恢复训练（完整恢复模型、优化器、调度器、计数与数据 RNG 状态）
python train.py configs/fcos/fcos_r50-caffe_fpn_gn-head_1x_coco.py \
  --device cuda --resume-from work_dirs/fcos_r50-caffe_fpn_gn-head_1x_coco/epoch_1.pth
```

## 显存与精度调优说明

- **跨框架精度对齐**：在 NVIDIA Ampere 及以上架构 GPU 上与 PyTorch 对齐数值时，建议在启动前设置 `NVIDIA_TF32_OVERRIDE=0` 关闭 TF32。
- **大模型（如 Grounding DINO）显存优化**：
  - 启动前设置 `use_temp_allocator=0` 允许临时张量共享显存池。
  - 在配置 `env_cfg` 中设置 `cudnn_workspace_ratio=0` 限制 cuDNN 临时工作区。
  - 在 `optim_wrapper.clip_grad` 中开启 `per_tensor=True`（L2 裁剪逐张量归约，避免拼接全模型梯度导致峰值显存翻倍）。
- **训练特性**：Jittor 后端已支持基于 `jittor.dataset.Dataset` 的多进程数据加载、`accumulative_counts` 梯度累积、`AmpOptimWrapper`（映射 `jt.flags.amp_level`）、`mpirun` MPI 分布式训练，以及 DINO / Grounding DINO 带 `padding_mask` 与 `valid_ratios` 的批量前向。
