# GrokDet 框架深度梳理

## 1. 全局架构一瞥

GrokDet 的本质是：**保留 MMDet 的模块资产（detector/head/loss/transform 等），vendoring mmcv 和 mmengine 中需要的部分，外层去掉 `@MODELS.register_module()` 注册机制，用一个自写的 `train.py` 替代 `mmengine.runner.Runner` 来编排训练**。

```mermaid
flowchart TD
    subgraph 配置层
        CFG["configs/ (原版 MMDet 风格)"]
    end

    subgraph 外层编排["GrokDet 外层 (已去注册化)"]
        TRAIN["train.py<br/>_LightRunner + _HookManager"]
        BUILDER["utils/builder.py<br/>build_detector / build_head / ..."]
        CATALOG["utils/explicit_catalogs.py<br/>__all__ → {name: class} 映射"]
    end

    subgraph 模块资产["MMDet 模块资产 (注册装饰器已注释)"]
        DET["models/detectors/"]
        BACK["models/backbones/"]
        HEAD["models/dense_heads/ + roi_heads/"]
        DS["datasets/ + transforms/"]
        EVAL["evaluation/"]
    end

    subgraph vendored["Vendored 底层 (内部仍有 registry)"]
        MMCV["mmcv/ (cnn bricks, ops)"]
        MMENG["mmengine/ (config, model, optim, hooks, registry)"]
    end

    CFG --> TRAIN
    TRAIN --> BUILDER
    BUILDER --> CATALOG
    CATALOG --> DET & BACK & HEAD & DS & EVAL
    DET & BACK & HEAD --> MMCV & MMENG
    DS & EVAL --> MMENG
    TRAIN --> MMENG
```

---

## 2. 注册机制是怎么去掉的

### 2.1 原版 MMDet 的注册机制原理

原版 MMDetection 使用 `mmengine.registry.Registry` 实现了**全局字符串→类对象的映射**：

```python
# 原版 mmdet：每个模块用装饰器注册
from mmdet.registry import MODELS

@MODELS.register_module()
class FasterRCNN(TwoStageDetector):
    ...

# 使用时通过字符串查找并实例化
model = MODELS.build(dict(type='FasterRCNN', backbone=...))
```

**原版 MMDetection 的 `Registry` 并不大量使用 `importlib.import_module`**。它的核心机制是：

1. **装饰器注册**：`@MODELS.register_module()` 在模块导入时把 `{类名: 类对象}` 写入 `Registry._module_dict`
2. **字符串查找**：`Registry.build(cfg)` 从 `_module_dict` 中用 `type` 字符串查找到类
3. **`default_scope` + init_default_scope**：通过 `importlib.import_module('mmdet')` 触发 `mmdet/__init__.py` 里的 `import mmdet.models` 等，从而触发所有 `@register_module()` 装饰器执行

所以 `importlib` 在原版中主要用在 **scope 初始化**（确保某个包的所有模块被导入从而触发装饰器）和 **dotted path fallback**（如 `mmdet.models.FasterRCNN`），**不是查找机制的核心**。

### 2.2 GrokDet 的替代方案：Explicit Catalog

GrokDet 的核心思路是**用 `__all__` 显式导出 + 静态模块映射 = 一个不需要装饰器注册、也不需要 `importlib` 的 catalog**。

#### 三层结构

```
┌─────────────────────────────────────────────────────────┐
│ 第1层：build_* 语义入口                                  │
│ build_detector → search_paths=['models.detectors']      │
│ build_head → search_paths=['models.dense_heads', ...]   │
│ build_loss → search_paths=['models.losses']             │
└───────────────────────┬─────────────────────────────────┘
                        ▼
┌─────────────────────────────────────────────────────────┐
│ 第2层：build_from_config(cfg, search_paths)             │
│ 遍历 search_paths，在每个 catalog 中查找 type 字符串      │
│ 找到类 → 直接 cls(**cfg) 实例化                          │
└───────────────────────┬─────────────────────────────────┘
                        ▼
┌─────────────────────────────────────────────────────────┐
│ 第3层：get_explicit_catalog(package_key)                 │
│ 1. _get_supported_modules() 返回静态映射（唯一真相源）     │
│    （34个包全部用显式 import 语句导入，无 importlib）       │
│ 2. 检查 package_key 是否在映射字典中                      │
│ 3. 读取包的 __all__                                     │
│ 4. 从包的 vars() 中提取 __all__ 声明的符号               │
│ 5. 返回 {类名: 类对象} 字典，LRU cache 缓存              │
└─────────────────────────────────────────────────────────┘
```

#### 各包的配合

每个包的 `__init__.py` 必须满足两个条件：

1. **显式 import**：`from .faster_rcnn import FasterRCNN`
2. **`__all__` 声明**：`__all__ = ['FasterRCNN', ...]`

例如 [models/detectors/\_\_init\_\_.py](file:///c:/Users/27979/Desktop/GrokDet-developing/models/detectors/__init__.py) 导出了 60+ 个 detector 类。

#### 模块文件的改法

```diff
 # models/detectors/faster_rcnn.py

-from mmdet.registry import MODELS
-from mmdet.utils import ConfigType, OptConfigType, OptMultiConfig
+# from mmdet.registry import MODELS
+from utils import ConfigType, OptConfigType, OptMultiConfig
 from .two_stage import TwoStageDetector

-@MODELS.register_module()
+# @MODELS.register_module()
 class FasterRCNN(TwoStageDetector):
     ...
```

模块内部的子组件构建也做了对应替换：

```diff
 # models/detectors/two_stage.py

-self.backbone = MODELS.build(backbone)
+from utils.builder import build_backbone, build_head, build_neck
+self.backbone = build_backbone(backbone)
```

### 2.3 并没有 100% 去掉 registry

> [!WARNING]
> 当前是**「外层去注册化 + 底层保留兼容」**的双轨状态。

| 组件 | 是否仍用 registry | 说明 |
|------|:-:|------|
| detectors/backbones/heads/losses | ❌ | `@MODELS.register_module()` 已注释，通过 `build_*` + catalog |
| datasets/transforms | ❌ | 通过 `build_dataset` / `build_pipeline` + catalog |
| evaluation | ❌ | 通过 `build_evaluator` + catalog |
| **Hooks** | ✅ | `HOOKS.build(hook_cfg)` — 仍走 vendored registry |
| **Visualizer** | ✅ | `VISUALIZERS.get(type)` — 仍走 vendored registry |
| **weight_init** | ✅ | `build_from_cfg` 走 registry fallback + `importlib` |
| **mmcv bricks** | ✅ | `build_norm_layer` 等走 mmcv 内部注册 |
| **optim_wrapper** | ✅ | `build_optim_wrapper` 走 mmengine 内部的 `OPTIM_WRAPPERS` |

---

## 3. 训练是怎么串起来的

### 3.1 原版 MMEngine Runner vs GrokDet train.py

| 原版 MMEngine Runner 职责 | GrokDet 的替代方式 |
|---|---|
| `Runner.__init__()` 统一构建所有组件 | [main()](file:///c:/Users/27979/Desktop/GrokDet-developing/train.py#L1081) 函数逐步构建 |
| `Runner.train()` 启动训练 | `main()` 中直接调用 `train_one_epoch()` 或 `train_by_iter()` |
| `EpochBasedTrainLoop` | [train_one_epoch()](file:///c:/Users/27979/Desktop/GrokDet-developing/train.py#L756) |
| `IterBasedTrainLoop` | [train_by_iter()](file:///c:/Users/27979/Desktop/GrokDet-developing/train.py#L863) |
| `ValLoop` | [validate_model()](file:///c:/Users/27979/Desktop/GrokDet-developing/train.py#L970) |
| Runner 对象 (hooks 的上下文) | [_LightRunner](file:///c:/Users/27979/Desktop/GrokDet-developing/train.py#L212) 数据容器 |
| Hook 调度系统 | [_HookManager](file:///c:/Users/27979/Desktop/GrokDet-developing/train.py#L190) |
| LogProcessor | [_SimpleLogProcessor](file:///c:/Users/27979/Desktop/GrokDet-developing/train.py#L106) |

### 3.2 为什么这条路能成立

关键是 MMDet 的 detector 已经有了清晰的算法接口：

```python
class BaseModel:
    def train_step(data, optim_wrapper) → log_vars   # 前向+反传+更新
    def val_step(data) → predictions                  # 纯推理
```

`train.py` 只需要：
1. 构建 model 并喂给 `train_step` 一个 `optim_wrapper`
2. 在正确的时机调用 hooks
3. 控制 epoch/iter 循环
4. 构建 evaluator 对 `val_step` 的输出做评测

### 3.3 完整训练流程

```mermaid
sequenceDiagram
    participant M as main()
    participant R as _LightRunner
    participant H as _HookManager
    participant Model
    participant DL as DataLoader
    participant E as Evaluator

    M->>M: Config.fromfile(config.py)
    M->>M: build_detector(cfg.model) → model
    M->>M: build_dataset → build_dataloader
    M->>M: build_optim_wrapper → build_scheduler
    M->>H: _build_runtime_hooks (HOOKS.build)
    M->>R: new _LightRunner(model, hooks, ...)
    
    H->>H: call('before_run', runner)
    H->>H: call('before_train', runner)
    
    loop 每个 epoch
        H->>H: call('before_train_epoch', runner)
        loop 每个 batch
            DL->>Model: data_batch
            H->>H: call('before_train_iter')
            Model->>Model: train_step(data, optim_wrapper)
            H->>H: call('after_train_iter')
        end
        H->>H: call('after_train_epoch')
        
        alt val_interval 到了
            H->>H: call('before_val')
            loop 验证 batch
                Model->>Model: val_step(data)
                Model->>E: evaluator.process()
            end
            E->>E: evaluate(size)
            H->>H: call('after_val')
        end
    end
    
    H->>H: call('after_train')
    H->>H: call('after_run')
```

---

## 4. `importlib.import_module` 问题 — ✅ 已解决

### 4.1 背景

原版 MMDetection 的注册机制**并不大量使用 `importlib.import_module`**。它的核心是 `@register_module()` 装饰器 + `Registry._module_dict` 字典查找。`importlib` 只在 scope 初始化和 dotted path fallback 时才用到。

GrokDet 之前在 `explicit_catalogs.py` 中使用 `import_module(package_key)` 将运行时字符串动态解析为模块，这损失了 IDE 静态分析能力和提前报错能力。

### 4.2 当前方案：静态模块映射 + 单一真相源

现在 [explicit_catalogs.py](file:///c:/Users/27979/Desktop/GrokDet-developing/utils/explicit_catalogs.py) 已经改为**静态模块映射**，完全消除了 `importlib` 依赖。`_get_supported_modules()` 是**唯一的真相源**（原先的 `SUPPORTED_EXPLICIT_PACKAGES` 白名单已删除，不再有两份数据需要同步）：

```python
@lru_cache(maxsize=1)
def _get_supported_modules() -> Dict[str, ModuleType]:
    # 34 个显式 import 语句 — 无 importlib
    import models.detectors as models_detectors
    import models.backbones as models_backbones
    import datasets
    # ...
    return {
        'models.detectors': models_detectors,
        'models.backbones': models_backbones,
        'datasets': datasets,
        # ...
    }

def get_explicit_catalog(package_key: str):
    supported_modules = _get_supported_modules()
    if package_key not in supported_modules:  # 直接查映射字典
        raise KeyError(f'Unsupported: {package_key}')
    module = supported_modules[package_key]
    return build_catalog(package_key, module)
```

这个设计与原版 MMDetection 的加载行为一致：**首次调用时全量加载所有包**（类似 MMDet 的 `import mmdet` 触发所有装饰器），之后走缓存。但不需要装饰器，也不需要 `importlib`。

### 4.3 改进效果

| 方面 | 改前 | 改后 |
|------|------|------|
| **动态依赖** | `importlib.import_module` | 完全消除，纯 `import` 语句 |
| **IDE 支持** | 字符串无法跳转/重构 | 所有 import 语句可被 IDE 静态解析 |
| **错误发现时机** | 运行时才报 `ModuleNotFoundError` | `_get_supported_modules()` 首次调用时即报错 |
| **真相源** | 白名单 + 映射字典两份数据 | `_get_supported_modules()` 字典为唯一真相源 |
| **新增包改动** | 改三处（白名单 + import + 字典） | 改两处（import + 字典） |
| **加载模式** | 与 MMDet 一致：首次调用时全量加载 | 同左，通过 `@lru_cache(maxsize=1)` 缓存 |

---

## 5. 项目当前状态评估

### 5.1 已稳定 ✅

| 组件 | 细节 |
|------|------|
| **三大范式** | Faster R-CNN (two-stage) / FCOS (anchor-free) / RetinaNet (anchor-based) 端到端验证通过 |
| **显式构建体系** | `builder.py` 覆盖 detector/backbone/neck/head/loss/taskutils/dataset/pipeline/evaluator/sampler |
| **训练循环** | EpochBased + IterBased 两种模式均实现 |
| **Checkpoint** | save/resume/load_from 完整支持 |
| **Hook 系统** | LoggerHook / CheckpointHook / ParamSchedulerHook / EMAHook / DistSamplerSeedHook 已接入 |
| **分布式** | torchrun 多卡训练已支持 |
| **Config 兼容** | 继续使用 `Config.fromfile()` 解析 MMDet 配置 |

### 5.2 已知技术债 ⚠️

| 问题 | 严重度 | 说明 |
|------|:------:|------|
| **configs 未验证** | 中 | 117 个配置系列只验证了 3 个 |
| **registry 双轨** | 低 | hooks/visualizer/weight_init 仍走 vendored registry |
| ~~`import_module`~~ | ~~已修复~~ | ~~已改为静态模块映射~~ ✅ |
| **train.py 过长** | 中 | 1336 行单文件，职责过多 |
| **TTA / Early Stopping** | 低 | 相关 hook 被跳过 |
| **`build_optimizer` 硬编码** | 低 | `builder.py` 中只支持 SGD/Adam/AdamW，但实际走的是 `mmengine.optim.build_optim_wrapper` |
| **custom_imports 不生效** | 低 | 配置中的 `custom_imports` 字段未处理 |
| **新增包需改两处** | 低 | 新增 catalog 需同时更新：`_get_supported_modules()` 中的 import 语句 + 返回字典条目 |

### 5.3 架构质量判断

> [!NOTE]
> 总体而言，这个重构**完成度比预期好得多**。核心设计（explicit catalog + build_from_config + _LightRunner）是合理的，代码风格一致，错误处理完善。主要问题不是"屎山"，而是**覆盖面有限 + 有些地方还在用旧机制**。

---

## 6. 未来方向

### 短期（立刻可做）

1. ~~将 `explicit_catalogs.py` 改为显式 import + 静态字典~~ ✅ 已完成
2. **添加 smoke test**：每个已验证模型 `config → build → one train_step → one val_step`
3. **拆分 `train.py`**：至少拆出 `_LightRunner`、`_HookManager`、`_SimpleLogProcessor` 到独立模块

### 中期（稳定期）

4. **扩大验证覆盖面**：优先验证 Cascade R-CNN、SSD、ATSS、TOOD、RTMDet
5. **决定 registry 残留去向**：建议保留 hooks/visualizer 的 vendored registry（成本最低），但把 `build_optimizer` 硬编码删除（因为已有 `build_optim_wrapper`）
6. **明确支持矩阵**：文档标注哪些模型/配置是"官方支持"的

### 长期（框架定位）

7. **将 `train.py` 收敛成 `LightTrainer` 类**：封装 `run()`, `train_epoch()`, `validate()` 
8. **考虑推理脚本**：当前只有训练入口，没有独立的 `inference.py` / `test.py`
9. **明确定位**：GrokDet 不应追求 100% 兼容 MMDet，而应做一个**边界清晰、检测主线稳定的独立框架**
