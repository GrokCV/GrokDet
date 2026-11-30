# 官方权重 COCO val2017 推理

在 GrokDet 根目录按 [Jittor 环境说明](../README_JITTOR.md) 安装依赖。使用 CUDA 12 的 30/40 系显卡，额外安装 PyTorch 以便在 CPU 上读取官方 `.pth`。模型前向由 Jittor 执行。COCO 根目录包含 `val2017/` 和 `annotations/instances_val2017.json`。

| 算法参数 | MMDetection 官方权重 |
|---|---|
| `faster_rcnn` | [R50-FPN 1×](https://download.openmmlab.com/mmdetection/v2.0/faster_rcnn/faster_rcnn_r50_fpn_1x_coco/faster_rcnn_r50_fpn_1x_coco_20200130-047c8118.pth) |
| `retinanet` | [R50-FPN 1×](https://download.openmmlab.com/mmdetection/v2.0/retinanet/retinanet_r50_fpn_1x_coco/retinanet_r50_fpn_1x_coco_20200130-c2398f9e.pth) |
| `fcos` | [Caffe R50-FPN GN 1×](https://download.openmmlab.com/mmdetection/v2.0/fcos/fcos_r50_caffe_fpn_gn-head_1x_coco/fcos_r50_caffe_fpn_gn-head_1x_coco-821213aa.pth) |
| `dino` | [四尺度 R50 12e](https://download.openmmlab.com/mmdetection/v3.0/dino/dino-4scale_r50_8xb2-12e_coco/dino-4scale_r50_8xb2-12e_coco_20221202_182705-55b2bba2.pth) |
| `grounding_dino` | [Swin-T COCO 微调](https://download.openmmlab.com/mmdetection/v3.0/grounding_dino/grounding_dino_swin-t_finetune_16xb2_1x_coco/grounding_dino_swin-t_finetune_16xb2_1x_coco_20230921_152544-5f234b20.pth) |

```bash
python experients/eval_coco.py fcos --coco-root /data/coco --output experients/runs/fp32-full-fcos \
    --checkpoint /data/weights/fcos_r50_caffe_fpn_gn-head_1x_coco-821213aa.pth
```

Grounding DINO 还需传入 `--vocab /data/bert-base-uncased/vocab.txt`。脚本会核对检测器权重和标注的 SHA-256，加载时逐项检查权重名及形状，并使用对应配置的测试流水线和类别顺序。默认每次前向处理一张图，共评估 5,000 张。加 `--limit 2` 可先验证少量图片。

每次运行的结果写入 `experients/runs/<算法>/<时间>/`，包括检测框、图像 ID、环境和六项 bbox AP。COCOeval 的 maxDets 取 GrokDet CocoMetric 默认的 [100, 300, 1000]。单位为 AP 点，取值范围 0 至 100。

```bash
python experients/compare.py --references /data/comparison_references.json experients/runs/fp32-full-*/metrics.json
```

每个模型最多传入一份完整评测的 `metrics.json`。可选的 `--references` 接受以算法参数（如 `fcos`）为键的 JSON 对象。每个模型可提供 `mmdet` 和 `pytorch` 数组，依次填写 box AP、AP50、AP75、AP_S、AP_M、AP_L。提供 MMDetection 基线时，括号中的数值表示与该基线相差的 AP 点数。省略参考文件即可单独查看 Jittor 实测结果。

全量运行可用 `--output` 指定固定的实验目录。若进程中断，用原命令加 `--resume` 从已保存的图像批次继续。脚本核对源码、配置、权重和运行环境后才会复用已有预测。

评测脚本在导入 Jittor 前设置 `NVIDIA_TF32_OVERRIDE=0`。跨框架比较时，请使用相同的精度设置。

对于保存了同权重 PyTorch 预测的实验，可以按图像和类别进行一对一匹配，检查框的 IoU、坐标差和置信度差。

```bash
python experients/compare_predictions.py RUN_DIR predictions.pkl /data/coco/annotations/instances_val2017.json --limit 2
```

## COCO 训练测速与断点恢复

`check_train.py` 通过项目的 `train.py` 运行 Jittor 检测器。默认将图像缩放为 320×256，batch size 为 1，使用指定的官方整模型权重初始化。这组设置用于单卡流程验证。测试用标注中的每个 image_id 都必须能在数据根目录的 `train2017/` 中找到。

```bash
python experients/check_train.py fcos --mode benchmark \
  --coco-root /data/coco --train-ann annotations/instances_train2017.json \
  --checkpoint /weights/fcos.pth --output experients/runs/bench-fcos

python experients/check_train.py fcos --mode two-epochs \
  --coco-root /data/coco --train-ann annotations/instances_train2017.json \
  --checkpoint /weights/fcos.pth --output experients/runs/two-epochs-fcos
```

用表中的算法参数和对应权重分别运行 `benchmark`，Grounding DINO 额外指定 `--vocab /weights/bert-base-uncased/vocab.txt`。每个模型按相同的 image_id 顺序处理 8 张训练图，排除前 2 步后统计每步耗时。首次 Jittor 编译可能延长计时。每步 JSONL 记录实际批次、损失和同步后的耗时。

在显存有限的 GPU 上训练 Grounding DINO 时，可以在启动 Python 前设置 `use_temp_allocator=0`，并增加 `--cudnn-workspace-ratio 0 --per-tensor-clip`。这些设置允许临时分配共享显存池、限制 cuDNN 工作区，并逐个张量计算全局 L2 梯度裁剪所需的平方和。

`two-epochs` 覆盖指定标注中的所有图像，逐轮核对每个 image_id 恰好出现一次。正式两轮运行将配置中的基础学习率按单卡 batch size 与官方参考全局 batch size 的比例线性缩放，保留模型配置的 warmup 和学习率调度。第一轮完成后会启动新进程严格恢复权重、优化器与调度器并训练第二轮。每轮记录首步真实梯度与参数更新的 L2 范数、参数哈希和权重文件 SHA-256。第三个进程加载第二轮权重，在 COCO 验证集首张图上走正常的 `test_step`，保存检测框数量和置信度检查结果。输出目录包含 `epoch1.json`、`resume.json`、`readback.json`、实际运行配置和两份 checkpoint。
