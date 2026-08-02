# GrokDet 框架梳理

## 1. 全局架构

GrokDet 当前的定位是：**保留 MMDetection 的模型、数据、评估等模块资产，vendoring 必要的 mmcv/mmengine 底层组件；外层用 explicit catalog 替代 MMDet 的模型注册体系，并用自有训练 runtime 替代完整的 `mmengine.runner.Runner`。**

`train.py` 不是一个极薄入口。它保留了训练主流程，方便调试和读代码：配置解析、分布式初始化、模型/数据/优化器构建、hook/context/loop 组装、resume/load 以及启动训练都能在入口文件里顺着看见。`runtime/` 则承接机制细节，避免训练循环、hook 调度、日志处理、checkpoint 适配等逻辑重新堆回单文件。

```mermaid
flowchart TD
    subgraph Config["配置层"]
        CFG["configs/<br/>MMDet 风格配置"]
    end

    subgraph Runtime["GrokDet 外层"]
        TRAIN["train.py<br/>CLI + 训练主编排"]
        RT["runtime/<br/>context / hooks / loops / builders"]
        BUILDER["utils/builder.py<br/>build_model / domain build_* / build_dataset ..."]
        CATALOG["utils/explicit_catalogs.py<br/>静态模块映射 + __all__ catalog"]
    end

    subgraph Assets["模型与数据资产"]
        DET["models/detectors"]
        MOT["models/mot"]
        VIS["models/vis"]
        REID["models/reid"]
        BACK["models/backbones"]
        HEAD["models/dense_heads / roi_heads / seg_heads"]
        DATA["datasets / transforms"]
        EVAL["evaluation"]
    end

    subgraph Vendor["Vendored 底层"]
        MMCV["mmcv<br/>cnn bricks / ops / transforms"]
        MMENG["mmengine<br/>config / hooks / optim / logging / evaluator"]
    end

    CFG --> TRAIN
    TRAIN --> RT
    TRAIN --> BUILDER
    RT --> BUILDER
    RT --> MMENG
    BUILDER --> CATALOG
    CATALOG --> DET & MOT & VIS & REID & BACK & HEAD & DATA & EVAL
    DET & MOT & VIS & REID & BACK & HEAD --> MMCV & MMENG
    DATA & EVAL --> MMENG
```

核心依赖方向是：

```text
train.py
  -> runtime
  -> utils.builder / utils.explicit_catalogs
  -> models / datasets / evaluation
  -> vendored mmcv / mmengine
```

`mmengine/` 和 `mmcv/` 仍应被视为 vendored dependency。GrokDet 自己的训练编排放在 `train.py` 和 `runtime/`，不塞进 `mmengine/`。

---

## 2. Explicit Catalog 构建体系

### 2.1 设计目标

GrokDet 的外层构建不依赖 MMDet 的 `@MODELS.register_module()` 装饰器注册。它使用显式导入和 `__all__` 导出构成静态 catalog：

```text
配置 dict(type='FasterRCNN', ...)
    -> build_model(cfg)
    -> build_from_config(cfg, search_paths=['models.detectors', 'models.mot', 'models.vis', 'models.reid'])
    -> get_explicit_catalog('models.detectors')
    -> 在 package.__all__ 暴露的符号中查找 FasterRCNN
    -> cls(**cfg)
```

这套机制的重点不是“动态发现所有模块”，而是让支持范围可见、可检查、可被 IDE/静态分析理解。

### 2.2 三层职责

| 层级 | 位置 | 职责 |
|---|---|---|
| 语义入口 | `utils/builder.py` | 按 detector/backbone/head/loss/dataset/evaluator 等领域提供 `build_*` 函数 |
| 通用构建 | `build_from_config()` | 遍历 search paths，从 catalog 中解析 `type` 并实例化 |
| 符号 catalog | `utils/explicit_catalogs.py` | 维护 package key 到模块对象的静态映射，并从 `__all__` 生成 `{name: object}` |

每个被 catalog 支持的包需要满足两个条件：

```python
from .faster_rcnn import FasterRCNN

__all__ = ['FasterRCNN']
```

例如 `models/detectors/__init__.py` 负责显式导出 detector 类，`utils/explicit_catalogs.py` 再把 `'models.detectors'` 映射到这个包模块。

### 2.3 Registry 边界

GrokDet 当前是“外层显式构建 + 底层保留兼容”的双轨状态：

| 组件 | 当前构建方式 |
|---|---|
| detectors / backbones / heads / losses | `utils.builder` + explicit catalog |
| datasets / transforms | `build_dataset` / pipeline builder + explicit catalog |
| evaluation metrics / evaluator | `build_evaluator` + explicit catalog |
| optim wrapper / optimizer constructor | GrokDet 显式解析后调用 vendored mmengine optim 组件 |
| hooks | 仍使用 vendored `HOOKS.build()` |
| visualizer | 仍使用 vendored `VISUALIZERS.get()` |
| mmcv bricks | 保留 mmcv 内部 registry，例如 norm/activation/conv bricks |

这个边界是有意保留的：模型/数据/评估这些 GrokDet 主要改造面走显式 catalog；hooks、visualizer 和 mmcv bricks 仍复用 mmengine/mmcv 的低层机制，后续按需再进行更改。

---

## 3. 训练 Runtime

### 3.1 文件分工

| 文件 | 职责 |
|---|---|
| `train.py` | 可调试的训练主编排：从 config 到 loop 启动的完整主线 |
| `runtime/context.py` | `RuntimeContext`，传给 MMEngine-style hooks 的上下文对象 |
| `runtime/loops.py` | `EpochBasedTrainLoop`、`IterBasedTrainLoop`、`ValLoop` |
| `runtime/hooks.py` | hook 构建、优先级排序、跳过策略和运行时必要 hook 校验 |
| `runtime/builders.py` | runtime 层 dataloader、visualizer、scheduler、evaluator、log processor 构建 |
| `runtime/checkpoint.py` | param scheduler checkpoint state 的保存/恢复适配 |
| `runtime/dist.py` | 分布式初始化、设备解析、DDP 包装 |
| `runtime/log_processor.py` | `LoggerHook` 需要的日志格式化接口 |
| `runtime/common.py` | config 转 plain dict、dataset metainfo 解析、metric helper 等共享工具 |

### 3.2 RuntimeContext 的角色

`RuntimeContext` 不复刻 Runner 全部语义，它的职责是提供当前 runtime 和 vendored hooks 所需的最小上下文：

```text
model / cfg / work_dir / logger / message_hub
optim_wrapper / param_schedulers
train_dataloader / val_dataloader
epoch / iter / max_epochs / max_iters
visualizer / log_processor
save_checkpoint()
```

MMEngine hooks 的方法签名仍然叫 `runner`，所以调用时仍会把 `RuntimeContext` 作为 `runner` 参数传入。

### 3.3 训练流程

```mermaid
sequenceDiagram
    participant M as train.py
    participant R as RuntimeContext
    participant H as HookManager
    participant T as TrainLoop
    participant V as ValLoop
    participant Model
    participant Eval as Evaluator

    M->>M: parse args / Config.fromfile
    M->>M: init distributed / resolve device
    M->>M: prepare work_dir / logger
    M->>Model: build_model + init_weights/load wrapper
    M->>M: build datasets + dataloaders
    M->>M: build optim_wrapper + param_schedulers
    M->>H: build_runtime_hooks
    M->>R: RuntimeContext(...)
    M->>T: build train loop
    M->>V: build val loop

    H->>R: before_run
    M->>R: resume_from / load_from
    H->>R: before_train

    loop train
        H->>R: before_train_epoch / before_train_iter
        T->>Model: train_step(data_batch, optim_wrapper)
        H->>R: after_train_iter / after_train_epoch
        opt validation interval
            H->>R: before_val / before_val_epoch
            V->>Model: val_step(data_batch)
            V->>Eval: process + evaluate
            H->>R: after_val_epoch / after_val
        end
    end

    H->>R: after_train
    H->>R: after_run
```

### 3.4 MMEngine Runner 对应关系

| MMEngine Runner 职责 | GrokDet 对应实现 |
|---|---|
| 统一构建 runtime 组件 | `train.py` 显式编排，细节分散到 `runtime.builders` 等模块 |
| 保存/恢复 checkpoint | `RuntimeContext.save_checkpoint()` + `train.py.maybe_resume_or_load()` |
| Hook lifecycle | `runtime.hooks.HookManager.call()` |
| EpochBasedTrainLoop | `runtime.loops.EpochBasedTrainLoop` |
| IterBasedTrainLoop | `runtime.loops.IterBasedTrainLoop` |
| ValLoop | `runtime.loops.ValLoop` |
| LogProcessor | `runtime.log_processor.SimpleLogProcessor` |

这套实现复用 detector 的标准接口：

```python
model.train_step(data_batch, optim_wrapper)
model.val_step(data_batch)
```

因此训练循环本身不需要理解具体检测算法，只负责状态推进、hook 调用、日志/评估/checkpoint 时机。

---

## 4. 当前能力边界

| 方向 | 当前状态 |
|---|---|
| 配置解析 | 使用 vendored `mmengine.config.Config.fromfile()`，保持 MMDet 风格配置 |
| 模型构建 | detector/backbone/neck/head/loss 等主路径走 explicit catalog |
| 数据构建 | dataset、sampler、batch sampler、pipeline 由 GrokDet builder 构建 |
| 训练循环 | 支持 epoch-based 和 iter-based 两种训练循环 |
| 优化器 | 使用 `optim_wrapper` 语义，不支持旧式裸 `optimizer` config |
| 参数调度 | 支持 MMEngine param scheduler，并处理 `convert_to_iter_based` |
| Checkpoint | 支持 save、resume_from、load_from，并保存 optim/message_hub/scheduler 状态 |
| Hook | 主路径覆盖 LoggerHook、CheckpointHook、ParamSchedulerHook、EMAHook、DistSamplerSeedHook 等 hook |
| 分布式 | 通过 vendored `mmengine.dist` 和 `MMDistributedDataParallel` 支持 torchrun 多卡 |
| 验证 | `ValLoop` 复用 evaluator，对 `BaseMetric` 和 `Evaluator` 做适配 |

---

## 5. 仍待处理的问题

| 问题 | 影响 | 说明 |
|---|---|---|
| 配置覆盖面不足 | 中 | 当前只验证过少量代表模型，仍需要系统性跑更多 config 系列 |
| 支持矩阵不明确 | 中 | 需要标注哪些模型、数据集、hook、scheduler 属于 GrokDet 官方支持范围 |
| TTA / EarlyStopping 未接入 | 低 | `PrepareTTAHook`、`EarlyStoppingHook` 目前会被 runtime 跳过 |
| `RuntimeInfoHook` 未支持 | 低 | 当前 runtime 直接拒绝该 hook，信息同步由轻量逻辑承担 |
| `custom_imports` 未处理 | 低 | MMDet 配置中的 `custom_imports` 字段不会自动生效 |
| 新增 catalog 包需要手动登记 | 低 | 新包需要同时在 package `__init__.py` 导出，并加入 `utils.explicit_catalogs._get_supported_modules()` |
| hooks/visualizer 仍走 registry | 低 | 这是当前保留的兼容边界；是否进一步显式化需要单独决策 |
| 缺少独立测试/推理入口 | 中 | 目前主入口是训练，尚无独立 `test.py` / `inference.py` |

---

## 6. 下一步建议

### 6.1 短期

1. 添加 smoke tests：覆盖 `config -> build -> one train_step -> one val_step`。
2. 建立最小支持矩阵：标注 detector、backbone、dataset、scheduler、hook 的支持状态。
3. 增加 checkpoint resume 回归测试：确保旧 checkpoint 和当前 checkpoint 格式都能按预期恢复。

### 6.2 中期

1. 扩大模型验证覆盖：优先 Cascade R-CNN、SSD、ATSS、TOOD、RTMDet 等主线模型。
2. 拆出独立 `test.py`：复用 `RuntimeContext` / `ValLoop` / evaluator 构建逻辑。
3. 决定 hooks/visualizer registry 边界：继续保留 vendored registry，或为常用 hook/visualizer 建显式 catalog。

### 6.3 长期

1. 明确 GrokDet 定位：不追求 100% 复刻 MMDetection，而是维护边界清晰、检测主线稳定的独立框架。
2. 控制 runtime 复杂度：`train.py` 保留可调试主流程，`runtime/` 保持机制模块化，避免重新长成隐形 Runner。
3. 为新增模型/组件建立贡献规范：新增包的 `__all__`、catalog 登记、smoke test、支持矩阵同步更新应成为固定流程。
