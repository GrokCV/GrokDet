# MOT17: SORT / DeepSORT / ByteTrack 的原生 Jittor 跟踪推理

新增组件通过现有显式目录和 `utils.builder.build_model` 构建，模型继承
`JtBaseModel` 并实现 `test_step` 所需的 predict 路径。入口配置位于
`configs/mot17_jittor/{sort,deepsort,bytetrack}_replay.py`。

## 运行接口

先按 [Jittor 安装说明](../README_JITTOR.md) 配置环境，再安装跟踪依赖：

```bash
python -m pip install motmetrics lap scikit-learn pytest
```

在仅安装 Jittor 的环境中自动选择后端，也可显式设置 `GROKDET_BACKEND=jittor`。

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
    frame_id=0, img_shape=(480, 640), ori_shape=(480, 640),
    scale_factor=(1., 1.)))
frame.pred_instances = InstanceData(
    bboxes=jt.array([[10., 20., 60., 140.]]),
    scores=jt.array([.9]), labels=jt.array([0]).int64())
video = TrackDataSample()
video.video_data_samples = [frame]
# Raw BGR uint8, shape T,C,H,W; use the actual resized frame for DeepSORT.
image = np.zeros((1, 3, 480, 640), dtype=np.uint8)
with jt.no_grad():
    result = model.test_step(dict(inputs=[image], data_samples=[video]))
print(result[0][0].pred_track_instances.instances_id.numpy())
```

每段视频的 `frame_id` 从零开始以重置轨迹；检测框为原图 xyxy 坐标，
`scale_factor` 把原图坐标映射至输入图。DeepSORT 必须传入对应真实图像，
其 ReID checkpoint 路径可覆盖 `cfg.model.reid.init_cfg.checkpoint`。
`jt.load` 可读取 OpenMMLab 原始 .pth 或导出的 Jittor .pkl，推理权重逐项检查。

## 算法迁移

- `models_jt/trackers/`：Jittor IoU 与距离运算；NumPy/SciPy Kalman；
  SORT 使用 motmetrics 分配，ByteTrack 使用 lap.lapjv。
- `models_jt/reid/`：ResNet50、全窗平均池化、带 BN/ReLU 的全连接层和
  128 维 embedding。保留原 Tracktor 参数命名映射；没有随意缺省随机特征权重。
- DeepSORT 批量 `grid_sample` 复现整数框裁剪与双线性缩放，并处理图像和框的边界。
- `models_jt/data_preprocessors/track_data_preprocessor.py`：序列张量的颜色转换、
  标准化、补边和元信息更新。
- `models_jt/task_modules/tracking/{kalman_filter,interpolation}.py`：原生 Jittor 侧卡尔曼滤波与 ByteTrack 输出插值（通过 `models.task_modules.tracking` 显式目录解析），包含空输入安全处理。

轨迹状态和线性分配保留 CPU NumPy/SciPy，实现不依赖 torch；这不是将所有
卡尔曼与匈牙利计算搬到 GPU。非空 momentum 缓冲和 ReID 的自定义重归一化
不在本次 MOT17 配置范围，收到这类配置会显式拒绝。

## 验证及范围

`tests/test_jittor_mot.py` 包括类别隔离、序列重置、空帧恢复、低分检测续接、
外观控制的关联，以及与独立 PyTorch 裁剪输出的比较。
外部实验目录还提供全 MOT17 half-val 回放、ReID 数值对照及转换模型的重载验证。

上述配置显式使用 `detector=None`，需要向 `DetDataSample.pred_instances` 注入
检测结果，验证范围为跟踪与 ReID 推理。虽然当前 `jittor` 分支已包含
[Faster R-CNN 等检测器](jittor-detection.md)，本次迁移未验证从原图开始的
检测加跟踪流程，也未迁移 YOLOX。ReID 不包含训练分类分支、训练损失或
从头训练流程。

在仓库根目录运行行为回归；无需模型权重、MOT17 数据或 PyTorch：

```bash
export GROKDET_BACKEND=jittor
python -m pytest -q tests/test_jittor_mot.py
python -c 'import jittor as jt; jt.flags.use_cuda = 1; import pytest; raise SystemExit(pytest.main(["-q", "tests/test_jittor_mot.py"]))'
```

第二条命令需要可用的 CUDA。裁剪测试使用仓库内的固定参考数据，生成方式见
[fixture 说明](../tests/fixtures/README.md)。

### 完整 MOT17 评测记录

2026-12-05，在 RTX 3090、Python 3.10、Jittor 1.3.11.0、CUDA 11.2/cuDNN 8
环境中，以 `d67bb09` 为迁移基线完成完整回放。对照为 MMDetection v3.3.0
`44ebd17` 和 GrokDet `33482d5`，两者使用 PyTorch 2.1.2+cu118。
MOT17 half-val 包含 7 段唯一视频、2,652 帧；各视频从原始一基帧号
`seqLength // 2 + 2` 开始。三套实现接收相同检测框，DeepSORT 各自读取真实
图像并计算 ReID。TrackEval 使用原始 MOT17 GT，开启预处理并评估 pedestrian。

三套实现的指标完全一致，原始轨迹框、分数与 ID 的逐帧差异均为零：

| 算法 | HOTA (%) | MOTA (%) | IDF1 (%) | IDSW（7 段视频合计） |
|---|---:|---:|---:|---:|
| SORT | 51.950 | 62.015 | 57.819 | 1950 |
| DeepSORT | 56.987 | 63.715 | 69.581 | 1092 |
| ByteTrack | 67.508 | 78.525 | 78.680 | 221 |

ReID 对照的最大绝对误差为 `9.4980001e-5`，平均绝对误差为 `1.3637049e-5`；
全部 273 项 embedding 权重加载成功，转换为 Jittor checkpoint 后重载输出逐值一致。
完整评测使用 OpenMMLab 预训练权重，没有重新训练模型。
这些结果限于上述固定环境和评测设置；仓库内的六项行为回归可独立运行，
完整评测的数据、权重与运行产物保留在原实验工作目录中。
