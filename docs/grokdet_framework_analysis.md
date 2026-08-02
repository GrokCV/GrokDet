# GrokDet 框架分析

## 1. 框架定位

GrokDet 是一个保留 MMDetection 算法资产与配置风格、同时重新组织构建和运行机制的 PyTorch 视觉框架。

它的核心结构可以概括为：

- 使用 vendored MMCV/MMEngine 提供配置、基础模块、优化器、分布式、日志、hook 和 checkpoint 等基础能力；
- 使用 `utils/builder.py` 与 `utils/explicit_catalogs.py` 构建业务对象，不依赖 MMDetection 的全局模型 Registry；
- 使用 `train.py`、`test.py` 与 `runtime/` 显式编排训练、验证和测试；
- 将 detector、MOT、VIS、ReID 作为同级的顶层模型领域；
- 保持 MMEngine `BaseModel` 的 `train_step`、`val_step`、`test_step` 契约，使不同算法可以由同一套 runtime 驱动。

GrokDet 保留 MMDetection 的配置语言、模型接口和数据结构，并复用部分 MMEngine Registry。框架的技术定位是：**以显式业务对象图替换 MMDetection 的隐式注册式组装，同时复用 vendored OpenMMLab 基础设施。**

```mermaid
flowchart TD
    CFG["MMDet 风格 Config"]

    subgraph Entry["入口层"]
        TRAIN["train.py"]
        TEST["test.py"]
    end

    subgraph Runtime["运行编排层"]
        CTX["RuntimeContext"]
        LOOP["Train / Val Loops"]
        HOOK["HookManager"]
        RB["runtime.builders"]
    end

    subgraph Build["显式构建层"]
        BM["build_model"]
        DOMAIN["领域 build_*"]
        CATALOG["explicit_catalogs"]
    end

    subgraph Model["模型对象图"]
        DET["detectors"]
        MOT["mot"]
        VIS["vis"]
        REID["reid"]
        COMP["backbones / necks / heads / losses / trackers"]
    end

    subgraph Data["数据与评估"]
        DS["datasets / transforms / samplers"]
        EV["evaluators / metrics"]
        ST["structures"]
    end

    subgraph Vendor["Vendored 基础设施"]
        MMCV["mmcv"]
        MME["mmengine"]
    end

    CFG --> TRAIN & TEST
    TRAIN --> CTX & LOOP & RB & BM
    TEST --> CTX & RB & BM
    BM --> CATALOG
    CATALOG --> DET & MOT & VIS & REID
    DET & MOT & VIS & REID --> DOMAIN
    DOMAIN --> COMP & DS & EV
    RB --> DS & EV
    DET & MOT & VIS & REID --> ST
    CTX & LOOP & HOOK & RB --> MME
    COMP --> MMCV & MME
    DS & EV & ST --> MME
```

## 2. 分层与依赖方向

GrokDet 由五个主要层次组成。

| 层次 | 主要位置 | 职责 |
|---|---|---|
| 入口层 | `train.py`、`test.py` | 读取配置、准备环境、组装运行对象并启动流程 |
| 运行编排层 | `runtime/` | context、loop、hook 生命周期、dataloader、scheduler、evaluator 和分布式适配 |
| 显式构建层 | `utils/builder.py`、`utils/explicit_catalogs.py` | 把配置字典解析成受支持的 Python 对象 |
| 业务资产层 | `models/`、`datasets/`、`evaluation/`、`structures/` | 算法、数据处理、评估与数据结构 |
| 基础设施层 | `mmcv/`、`mmengine/` | vendored 通用能力与 OpenMMLab 接口兼容 |

各层遵循以下依赖方向：

```text
train.py / test.py
  -> runtime + utils.builder
  -> models / datasets / evaluation / structures
  -> vendored mmcv / mmengine
```

入口层承担 composition root 的角色：它知道如何把配置、模型、数据、优化器、hook 和 loop 组合成一次运行。具体算法不反向依赖入口或 runtime；模型只依赖领域 builder、结构类型以及 vendored 基础类。

## 3. 配置与显式构建体系

### 3.1 Config 的作用

配置仍由 vendored `mmengine.config.Config.fromfile()` 读取。配置负责描述对象图，但不负责执行动态 import 或触发注册副作用。

典型模型配置：

```python
model = dict(
    type="FCOS",
    backbone=dict(type="ResNet", depth=50),
    neck=dict(type="FPN", ...),
    bbox_head=dict(type="FCOSHead", ...))
```

会被解释为一棵递归对象图，而不是提交给一个全局 `MODELS.build()`。

### 3.2 Catalog 的实现

`utils/explicit_catalogs.py` 维护逻辑 package key 到已直接导入模块的静态映射，例如：

```text
models.detectors -> models.detectors
models.backbones -> models.backbones
datasets.transforms -> datasets.transforms
evaluation.metrics -> evaluation.metrics
```

`get_explicit_catalog()` 只接受已登记的 package key，并只暴露该 package `__all__` 中声明且真实绑定在模块命名空间中的符号。它还会检查：

- `__all__` 必须是 list 或 tuple；
- 每个导出名必须是非空字符串；
- 不允许重复名称；
- 导出名称必须真实存在于模块中。

模块表和每个 catalog 都使用 `lru_cache` 缓存。因此它是一个静态、严格、进程内复用的符号索引，而不是运行时扫描器。

### 3.3 Builder 的解析规则

`build_from_config()` 是通用解析核心：

1. 复制配置并合并 `default_args`；
2. 取出 `type`；
3. 按 `search_paths` 顺序查询显式 catalog；
4. 找到类后用剩余配置作为构造参数；
5. 区分“符号未找到”和“类已找到但初始化失败”。

`type` 既可以是字符串，也可以直接是类对象；已经构建的 `nn.Module` 在部分 builder 中可以原样返回。

这一设计把“支持哪些类”与“到哪里查找”变成了可见代码。类名冲突则由 `search_paths` 的顺序决定，而不是由全局 Registry 的最后注册者决定。

### 3.4 顶层宽搜索与内部窄搜索

顶层模型使用：

```text
build_model
├── models.detectors
├── models.mot
├── models.vis
└── models.reid
```

这是一个宽入口，因为配置根节点可能属于四种模型领域。

进入模型内部后使用范围更明确的领域 builder：

```text
build_detector       -> models.detectors
build_backbone       -> models.backbones
build_neck           -> models.necks
build_head           -> dense/seg/roi head packages
build_loss           -> models.losses
build_tracker        -> models.trackers
build_tracking_head  -> models.tracking_heads
build_reid           -> models.reid
build_taskutils       -> assigner/coder/sampler/tracking task modules
```

例如 DeepSORT 的构造函数分别调用 `build_detector()`、`build_reid()` 和 `build_tracker()`；FCOS 等单阶段 detector 分别调用 `build_backbone()`、`build_neck()` 和 `build_head()`。这种递归组装为对象图中的每个节点保留了明确的领域约束。

## 4. 模型架构

### 4.1 四个同级顶层领域

| 领域 | 输入语义 | 输出语义 | 典型内部组成 |
|---|---|---|---|
| detector | 单图 batch，通常为 `N,C,H,W` | `DetDataSample` | backbone + neck + detection head |
| MOT | 视频/帧序列，通常为 `N,T,C,H,W` | 带 `pred_track_instances` 的 `TrackDataSample` | detector + tracker，可选 ReID/track head |
| VIS | 视频帧序列 | 带 mask/track 结果的 `TrackDataSample` | detector 或 backbone + tracking head + tracker |
| ReID | 目标裁剪图像 | embedding 或 ReID prediction | backbone + pooling/neck + ReID head |

四者是用户配置根节点的不同模型类型。MOT 和 VIS 可以组合 detector，但这是一种依赖关系，不是继承层级上的从属关系。

### 4.2 Detector 组合模式

单阶段 detector 的对象图是：

```text
SingleStageDetector
├── data_preprocessor
├── backbone
├── neck (optional)
└── bbox_head
```

两阶段 detector 的对象图是：

```text
TwoStageDetector
├── data_preprocessor
├── backbone
├── neck (optional)
├── rpn_head
└── roi_head
```

模型构造函数负责把 detector 级 `train_cfg`/`test_cfg` 下传给具体 head。算法前向接口统一为：

- `mode="loss"`：返回 loss 字典；
- `mode="predict"`：返回填充预测字段后的 data samples；
- `mode="tensor"`：返回不含后处理的网络输出。

### 4.3 MOT、VIS 与 ReID 的组合模式

`BaseMOTModel` 提供 detector、ReID、motion、track head、tracker 的能力属性，并定义视频模型的 `loss/predict/_forward` 接口。具体算法选择不同的组合方式：

```text
DeepSORT    = detector + ReID + tracker
ByteTrack   = detector + tracker
QDTrack     = detector + tracking head + tracker
MaskTrackRCNN = two-stage detector + tracking head + tracker
Mask2FormerVideo = backbone + tracking head
```

这说明 tracker 与 tracking head 是不同角色：tracker 通常维护在线轨迹状态并执行关联；tracking head 是模型内可训练的特征或时序预测组件。

`BaseReID` 使用本地的 backbone、neck 和 head builder，遵循同一个 `BaseModel` 训练/预测契约，因此既可以作为顶层模型训练，也可以作为 MOT 的嵌套子模型。

### 4.4 BaseModel 契约

顶层模型最终建立在 vendored `mmengine.model.BaseModel` 上。该类在本仓库中已经改为通过 explicit catalog 构建 data preprocessor，并提供：

```text
train_step
  -> data_preprocessor(training=True)
  -> forward(mode="loss")
  -> parse_losses
  -> optim_wrapper.update_params

val_step / test_step
  -> data_preprocessor(training=False)
  -> forward(mode="predict")
```

因此 runtime 不需要理解 FCOS、Faster R-CNN、DeepSORT 或 Mask2FormerVideo 的内部算法。只要顶层模型正确实现 `forward` 的三种 mode，就能接入统一训练和测试协议。

## 5. 数据与评估架构

### 5.1 Dataset 与 pipeline

`build_dataset()` 先把配置中的 pipeline 逐项构建，再实例化 dataset。transform 的搜索范围是：

```text
datasets.transforms
mmcv.transforms
```

Dataset、transform 和 sampler 因而与模型使用同一种显式解析机制。

### 5.2 Sampler、batch sampler 与 DataLoader

`runtime.builders.build_dataloader_from_cfg()` 负责读取 dataloader 配置；底层 `utils.builder` 分别构建 sampler、batch sampler 和 PyTorch `DataLoader`。

Sampler 搜索 vendored `mmengine.dataset` 与项目 `datasets.samplers`。默认 collate 会：

- 堆叠同形状 tensor；
- 对不同高宽的 3D 图像 tensor 做右下补零；
- 将 `BaseDataElement` 保留为列表；
- 对其他字段按 batch 收集。

这是一套项目自有的数据装载策略，并非直接调用 MMEngine Runner 的 dataloader builder。

### 5.3 DataSample

`structures/` 是模型、数据 pipeline 和 evaluator 的共享协议层。检测使用 `DetDataSample`/`InstanceData`，视频跟踪使用 `TrackDataSample`，ReID 使用 `ReIDDataSample`。

DataSample 把图像元信息、标注和预测放在同一结构中，使模型输出可以直接传给 evaluator，也使检测与视频任务能够共享 `BaseModel` step 接口。

### 5.4 Evaluator

`build_evaluator()` 从 `evaluation.metrics` 与 `evaluation.evaluator` 显式构建 metric/evaluator，并递归处理 `metrics` 子配置。运行层同时适配：

- 单个 `BaseMetric`；
- 包含多个 metric 的 MMEngine `Evaluator`；
- 多数据集 evaluator 的 dataset metadata。

验证循环调用 `model.val_step()`，测试入口调用 `model.test_step()`；输出经过 `process_eval_batch()` 交给 evaluator 的 `process/evaluate` 协议。

## 6. Runtime 架构

### 6.1 RuntimeContext

`RuntimeContext` 是传给 MMEngine-style hook 的 runner 兼容对象。它集中持有：

- model、config、work directory 和 logger；
- message hub、visualizer 和 log processor；
- optimizer wrapper 与 schedulers；
- train/val/test dataloader；
- epoch、iter、最大训练长度和恢复位置；
- hook manager 与 checkpoint 保存入口。

它不是一个通用依赖注入容器，而是 hook 与 loop 共享的可变运行状态。MMEngine hook 方法仍以 `runner` 命名形参，因此 GrokDet 把 `RuntimeContext` 作为 runner 兼容面传入。

同一个 context 同时服务训练和测试。测试场景使用不含优化器和训练 dataloader 的 context，并附加 `test_dataset`、`test_dataloader` 与轻量 `test_loop` 属性，以兼容 MMEngine-style test hooks。

### 6.2 Loop

训练支持两种明确实现：

| Loop | 推进单位 | 验证时机 |
|---|---|---|
| `EpochBasedTrainLoop` | epoch | 每若干 epoch |
| `IterBasedTrainLoop` | global iteration | 每若干 iteration |

二者都调用 `model.train_step(data_batch, optim_wrapper)`，并在各生命周期节点调用 hook。`ValLoop` 调用 `model.val_step()` 并驱动 evaluator。

测试没有独立类形式的 `TestLoop`；`test.py.run_test()` 直接实现 inference mode、test hook 生命周期、`model.test_step()`、结果处理和 evaluator 汇总。

### 6.3 训练生命周期

下面的时序图展示 `train.py` 如何组装运行环境，并通过 `RuntimeContext`、`HookManager`、训练循环和验证循环驱动统一的模型接口。

```mermaid
sequenceDiagram
    participant E as train.py
    participant C as RuntimeContext
    participant H as HookManager
    participant T as TrainLoop
    participant V as ValLoop
    participant M as Model
    participant EV as Evaluator

    E->>E: parse args / Config.fromfile
    E->>E: setup environment / distributed / device
    E->>E: prepare work_dir / logger / randomness
    E->>M: build_model / optional init_weights / DDP wrap
    E->>E: build datasets + dataloaders
    E->>E: build optim_wrapper + param_schedulers
    E->>H: build_runtime_hooks
    E->>C: RuntimeContext(...)
    E->>T: build EpochBasedTrainLoop or IterBasedTrainLoop
    E->>V: build ValLoop

    E->>H: before_run(C)
    alt resume_from
        E->>M: load model state
        E->>C: restore optimizer / scheduler / message hub
    else load_from
        E->>M: load model weights
    end
    opt checkpoint loaded
        E->>H: after_load_checkpoint(C)
    end
    E->>H: before_train(C)

    loop epoch or iteration window
        opt EpochBasedTrainLoop
            T->>H: before_train_epoch(C)
        end
        loop one or more train batches
            T->>H: before_train_iter(C, data_batch)
            T->>M: train_step(data_batch, optim_wrapper)
            M->>M: preprocess -> loss -> backward/update
            M-->>T: log_vars
            T->>H: after_train_iter(C, log_vars)
        end
        opt EpochBasedTrainLoop
            T->>H: after_train_epoch(C)
        end
        opt validation interval
            T->>V: run()
            V->>H: before_val / before_val_epoch
            loop each validation batch
                V->>H: before_val_iter(C, data_batch)
                V->>M: val_step(data_batch)
                M->>M: preprocess -> predict
                M-->>V: data samples
                V->>EV: process(data_batch, outputs)
                V->>H: after_val_iter(C, outputs)
            end
            V->>EV: evaluate(dataset_size)
            EV-->>V: metrics
            V->>H: after_val_epoch / after_val
        end
    end

    E->>H: after_train(C)
    E->>H: after_run(C)
```

`EpochBasedTrainLoop` 和 `IterBasedTrainLoop` 共享 batch 级训练协议；前者额外触发 epoch 级 hook，后者按全局 iteration 推进并按 iteration 间隔验证。两种循环都只依赖 `BaseModel.train_step()` 和 `BaseModel.val_step()`，不需要了解具体算法结构。

### 6.4 推理流程

`test.py` 是测试和推理的 composition root。它分别构建 test dataset/dataloader、顶层模型、checkpoint、RuntimeContext、hooks 和 evaluator，然后在 `torch.inference_mode()` 下逐 batch 调用 `model.test_step()`。

```mermaid
flowchart LR
    CFG["Config + CLI"] --> ENTRY["test.py"]
    CKPT["Checkpoint / init_cfg"] --> LOAD["加载或初始化权重"]

    ENTRY --> DATA["build_dataset<br/>build_dataloader"]
    ENTRY --> MODEL["build_model"]
    MODEL --> LOAD
    DATA --> CTX["RuntimeContext + HookManager"]
    LOAD --> CTX

    CTX --> BATCH["data_batch"]
    BATCH --> STEP["model.test_step"]
    STEP --> PRE["data_preprocessor<br/>training=False"]
    PRE --> FORWARD["forward mode=predict"]
    FORWARD --> PREDICT["model.predict"]
    PREDICT --> SAMPLE["Det / Track / ReID DataSample"]

    SAMPLE --> EVAL["Evaluator / Metric"]
    SAMPLE --> DUMP["Prediction Dump"]
    SAMPLE --> VIS["VisualizationHook"]
```

模型类型只影响 `predict()` 内部实现：detector 生成检测结果，MOT/VIS 处理视频帧和轨迹状态，ReID 生成表征或分类结果。入口、数据预处理、hook 生命周期和 evaluator 协议保持一致。

当配置了 evaluator 时，预测结果由 `process_eval_batch()` 传给 metric，并在所有 batch 完成后调用 `evaluate()`；`--out` 会附加 `DumpDetResults`，`--show` 或 `--show-dir` 则通过 visualization hook 消费同一批预测结果。

### 6.5 Hook 生命周期

`HookManager` 只负责：

- 按 MMEngine priority 排序；
- 保存 hook 列表；
- 按生命周期方法名逐个调用。

hook 对象本身仍由 vendored `HOOKS.build()` 构建。运行层会校验必需 hook、checkpoint 语义以及 loop 兼容性，并明确拒绝未接线的 hook 类型。

Checkpoint 保存由 `RuntimeContext.save_checkpoint()` 实现，包含模型、optim wrapper、optimizer、scheduler、epoch/iter、message hub 与 metadata。加载权重和恢复完整训练状态由入口编排。

### 6.6 Optimizer、scheduler、visualizer 与分布式

- Optimizer/optim wrapper 通过 vendored `build_optim_wrapper()` 构建；
- Param scheduler 类从 `mmengine.optim` explicit catalog 解析；
- Visualizer 通过 vendored `VISUALIZERS.get()` 获取实例；
- 分布式由 `runtime/dist.py` 初始化，并使用 `MMDistributedDataParallel` 包装模型；
- 具体 CUDA device 在分布式模式下由 `LOCAL_RANK` 决定。

因此 runtime 是“显式编排”，但没有重新实现 PyTorch 分布式、MMEngine optimizer 或 hook 本体。

## 7. Registry 与 vendoring 的真实边界

GrokDet 的显式构建作用于业务对象图；基础设施层保留必要的 Registry。具体边界如下：

| 子系统 | 构建方式 |
|---|---|
| 顶层模型、模型组件 | explicit catalog + 领域 builder |
| data preprocessor | vendored `BaseModel` 中的 explicit catalog |
| dataset、transform、sampler | explicit catalog + 项目 builder |
| evaluator、metric | explicit catalog + 项目 builder |
| param scheduler | `mmengine.optim` explicit catalog |
| hook | MMEngine `HOOKS.build()` |
| visualizer | MMEngine `VISUALIZERS.get()` |
| optimizer/optim wrapper | MMEngine `build_optim_wrapper()` |
| MMCV 基础 bricks | MMCV 自身实现与内部机制 |

`runtime/hooks.py` 还会把 SWA/EMA 辅助类主动登记到 MMEngine `MODELS`，供相应 hook 构建。这进一步说明 Registry 是被限制在基础设施兼容面，而不是被物理删除。

这种边界的架构意义是：

- 业务模型支持范围由静态 catalog 决定；
- hook、可视化、优化器等通用机制继续复用成熟基础设施；
- vendored 代码可以保留上游内部抽象，而不会重新控制 GrokDet 的模型对象图。
