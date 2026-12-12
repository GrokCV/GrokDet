# AGENTS.md — GrokDet 快速上手指南（面向开发者与 AI 助手）

> 目的：用最少的阅读量理解仓库、跑通实验、安全地修改代码。先读本文件，再按需深入
> `README.md`、`README_JITTOR.md`、`docs/grokdet_framework_analysis.md`、`docs/jittor.md`。

## 0. 一句话概览

GrokDet 是基于 MMDetection 改造的视觉检测研究框架（检测 / 实例与全景分割 / MOT / VIS / ReID / 视觉-语言检测）。
它**保留 MMDet 的配置语言、模型接口和数据结构**，但：

- **不使用全局 Registry 组装业务对象**，改为 `utils/builder.py` + `utils/explicit_catalogs.py` 的显式构建；
- **不使用 MMEngine Runner**，训练/测试由 `train.py`、`test.py` + `runtime/` 显式编排；
- `mmcv/`、`mmengine/` 是**仓库内 vendored 并已修改的副本**，不要用 pip 安装官方 mmcv/mmengine/mmdet 覆盖；
- 支持 PyTorch（默认，`models/`）与 Jittor（`models_jt/`）双后端，共用 configs 和入口。

---

## 第一部分 · 使用指南：如何运行实验

### 1. 环境准备与安装

```bash
conda create -n grokdet python=3.12 -y && conda activate grokdet
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118   # 按 CUDA 版本选择
pip install scipy pyyaml opencv-python pycocotools tqdm matplotlib tensorboard rich termcolor \
  addict yapf shapely terminaltables fairscale jsonlines nltk pycocoevalcap transformers seaborn lap \
  motmetrics scikit-image ninja
pip install -v -e . --no-build-isolation   # 编译 vendored mmcv 的 C++/CUDA 算子（mmcv._ext），耗时数分钟
```

- `setup.py` 只打包 `mmcv`（算子扩展）。可用 `MMCV_WITH_OPS=0` 跳过算子编译、`FORCE_CUDA=1` 在无 GPU 机器上强制编 CUDA 版、`MAX_JOBS` 控制并行度。
- 入口脚本会把仓库根目录加入 `sys.path`，**请在仓库根目录运行命令**（包名 `models`、`datasets`、`utils` 等都是顶层包）。
- Jittor 环境见 `README_JITTOR.md`（需 `numpy<2.0`；用 `GROKDET_BACKEND=jittor` 选择后端）。
- 推荐两个后端各用一个独立 conda 环境（如 `grokdet` = PyTorch，`grokdet-jittor` = Jittor）。AI 助手运行命令前先确认所用环境，非交互 shell 中可用 `conda run -n <env> python ...` 或 `<conda_prefix>/envs/<env>/bin/python`；Jittor 环境里没有 torch，需同时设置 `GROKDET_BACKEND=jittor`。
- PyTorch 后端构建大多数检测器（如 FCOS）都依赖 `mmcv._ext`。如果 `MMCV_WITH_OPS=0` 跳过了算子编译，连 `build_model` 都会失败。

### 2. 数据集组织

默认 COCO 格式，相对仓库根目录（`data` 已被 `.gitignore` 忽略，可软链接）：

```text
data/coco/{annotations/, train2017/, val2017/}
```

数据根路径、标注文件在 `configs/_base_/datasets/*.py` 中通过 `data_root` / `ann_file` / `data_prefix` 设置。其他数据集（VOC、LVIS、Cityscapes、MOT17、YouTube-VIS、RefCOCO 等）的 base config 同在该目录。

### 3. 配置选择

- 配置为 MMDet 风格 Python 文件：`configs/<算法>/<名称>.py`，通过 `_base_` 继承 `configs/_base_/{models,datasets,schedules}/` 与 `default_runtime.py`。
- 命名约定沿用 MMDet：`<模型>_<骨干>_<neck>_<GPU数>x<每卡batch>-<schedule>_<数据集>.py`，如 `fcos_r50-caffe_fpn_gn-head_1x_coco.py`。
- `config` 中 `model.type` 等字段的值必须是对应 package `__all__` 中导出的**类名**（见第二部分 §2）。
- 已在 GrokDet 中验证的方法以 GrokCV 自研方法为主；继承自 MMDet 的大部分配置“原则上可用”，用于关键结论前需自行验证。Jittor 已验证算法列表见 `README_JITTOR.md §7`。

### 4. 训练 / 测试 / 推理入口

```bash
# 训练（单卡 / 单机多卡）
python train.py <config> [--work-dir DIR] [--device cuda:0]
torchrun --nproc_per_node=4 train.py <config> --launcher pytorch

# 测试评估 / 导出预测 / 可视化
python test.py <config> <ckpt.pth>
python test.py <config> <ckpt.pth> --out preds.pkl          # 必须以 .pkl/.pickle 结尾
python test.py <config> <ckpt.pth> --show-dir work_dirs/vis
python test.py <config> <ckpt.pth> --cfg-options a.b=c        # 仅 test.py 支持 --cfg-options
torchrun --nproc_per_node=2 test.py <config> <ckpt.pth> --launcher pytorch
```

- 输出目录与日志：`train.py` 默认写入 `<work_dir 或 ./work_dirs>/<config名>/<时间戳>/train.log`（仅 rank0）；`test.py` 直接写入 `<work_dir 或 ./work_dirs/<config名>>/test_<时间戳>.log`。
- `train.py` **没有** `--cfg-options`：要改参数请新建一个继承原配置的小 config。
- 组合式跟踪配置（子模块自带 `init_cfg`）可以省略 `test.py` 的 checkpoint 参数。
- `--tta` 当前不支持。

### 5. 权重初始化、恢复训练与 AMP

| 需求 | 用法 | 说明 |
|---|---|---|
| 预训练骨干 | `backbone.init_cfg=dict(type='Pretrained', checkpoint=...)` | 在 `model.init_weights()` 中加载 |
| 用已有权重初始化新实验 | `--load-from X.pth` 或 cfg `load_from` | 只加载模型参数，从 epoch 0 开始 |
| 恢复中断的训练 | `--resume-from X.pth` 或 cfg `resume_from` | 恢复模型、optim_wrapper、scheduler、message_hub、epoch/iter、数据 RNG |

- `resume_from` 与 `load_from` **互斥**；CLI 的 `--resume-from` 会覆盖 cfg 的 `load_from`。
- `cfg.resume=True`（自动找最新 ckpt）**不支持**，必须显式给路径。
- 严格匹配默认开启：`train.py` 中 `checkpoint_cfg=dict(resume_strict=True, load_strict=True)`，加载部分权重时需设为 `False`；`test.py` 默认 `strict=False`，需精确匹配时加 `--strict`。
- 恢复训练时跳过 `init_weights()`；恢复用的 ckpt 必须含 `optim_wrapper`、`scheduler`（若配置了）、`message_hub`、`epoch`、`iter`。
- **AMP**：`optim_wrapper = dict(type='AmpOptimWrapper', loss_scale='dynamic', optimizer=..., clip_grad=...)`，参考 `configs/retinanet/retinanet_r50_fpn_amp-1x_coco.py`。也可在子配置写 `_base_.optim_wrapper.type = 'AmpOptimWrapper'`。Jittor 后端同样支持 `AmpOptimWrapper`（设置 `jt.flags.amp_level`，默认 `3`，忽略 `loss_scale`，显式请求 BF16 会报错）。必须使用 `optim_wrapper`，旧式 `optimizer=` 配置会报错。
- Jittor 权重转换：`python -m tools.convert_checkpoint export|convert ...`（见 `README_JITTOR.md §4`）。

### 6. 常见报错、使用限制与排查

| 报错 / 现象 | 原因与处理 |
|---|---|
| `Failed to resolve type "X" from candidates [...]` | 类未在对应 package 的 `__all__` 中导出，或 package 不在 builder 的 search_paths / catalog 白名单中 |
| `default_hooks.logger / param_scheduler / checkpoint ... is required` | 必须配置 `LoggerHook`、`ParamSchedulerHook`、`CheckpointHook`（通常继承 `default_runtime.py` 即可） |
| `... is unsupported` (`ProfilerHook`、`EarlyStoppingHook`、`PrepareTTAHook`、`RuntimeInfoHook`) | 当前精简 runtime 未接线，删除这些 hook |
| `dataloader.sampler is required` | 每个 dataloader 必须显式写 `sampler=dict(type='DefaultSampler', shuffle=...)` |
| `... requires a finite sampler` | 无限采样器只能用于按 iter 训练。自定义无限采样器在类上声明 `is_infinite = True`，子类自动继承 |
| `IterBasedTrainLoop requires CheckpointHook(by_epoch=False)` / `by_epoch=True` scheduler 报错 | 按 iter 训练时设 `CheckpointHook(by_epoch=False)`，scheduler 用 `by_epoch=False` 或 `convert_to_iter_based=True` |
| `... produced zero batches` | 检查数据路径、标注、`batch_size`、`drop_last`、`filter_cfg` |
| `Unsupported train loop type` | 只支持 `EpochBasedTrainLoop` / `IterBasedTrainLoop`，未写 `type` 时按是否有 `max_iters` 推断 |
| `mmcv._ext` 导入失败 / 算子不可用 | 未编译或编译环境不匹配，重新执行 `pip install -v -e . --no-build-isolation`；可用 `mmengine.utils.dl_utils.misc.mmcv_ops_available()` 检查 |
| 两个后端都装了却想用 Jittor | 设置 `GROKDET_BACKEND=jittor`（默认优先 PyTorch） |
| Grounding DINO 找不到词表 | 设置 `GROKDET_BERT_VOCAB=/path/to/vocab.txt` |
| 分布式下 device 不对 | 分布式时 device 总由 `LOCAL_RANK` 决定，`--device` 只用于单进程 |

---

## 第二部分 · 开发指南：如何修改框架

### 1. 目录结构与关键文件

```text
train.py / test.py        # composition root：组装 config→model→data→hooks→loop，全流程可读
runtime/
  builders.py             # dataloader / optim_wrapper / scheduler / visualizer / evaluator / loop 配置解析与校验
  loops.py                # EpochBasedTrainLoop、IterBasedTrainLoop、ValLoop（测试循环在 test.py: run_test）
  context.py              # RuntimeContext：传给 hook 的 runner 兼容对象 + save_checkpoint
  hooks.py                # HookManager、hook 构建与必需/禁用 hook 校验
  task_hooks/             # GrokDet 项目 Hook（可视化、YOLOX 模式切换、MeanTeacher 等）
  log_processor.py, common.py
utils/
  builder.py              # build_from_config 与各领域 build_*（build_model/backbone/neck/head/loss/...）
  explicit_catalogs.py    # 逻辑包名 → 模块，基于 __all__ 的严格符号索引
backends/                 # 后端抽象（pytorch_backend / jittor_backend）；catalog_tables.py 是 catalog 白名单，checkpoint.py 处理共享 scheduler 状态
models/                   # PyTorch 模型：detectors, mot, vis, reid, backbones, necks, dense_heads, roi_heads,
                          #   seg_heads, losses, layers, task_modules, trackers, tracking_heads, language_models, data_preprocessors
models_jt/                # Jittor 镜像实现（结构与 models/ 对应）
datasets/                 # 数据集、transforms（PyTorch）、numpy_transforms.py（Jittor）、samplers、api_wrappers
evaluation/               # metrics、evaluator、functional
structures/               # DetDataSample / TrackDataSample / ReIDDataSample、bbox、mask —— 模型/数据/评估的共享协议
visualization/            # Det/Track Visualizer
mmcv/ mmengine/           # vendored 基础设施（Config、BaseModel、optim、hooks 基类、ops 等），已做本地修改
configs/                  # 实验配置；_base_/ 为公共基础配置
tools/convert_checkpoint.py  # PyTorch → Jittor 权重转换
docs/                     # 框架分析与 Jittor 详细文档
```

依赖方向（消费者 → 依赖）：`train/test → runtime → datasets/visualization → evaluation → datasets`；`models/datasets → mmcv/mmengine/structures/utils`。
**当前模块级零循环导入**，修改时不要引入新的环：叶子模块应直接从叶子模块导入，不要反向 import 包级 facade（如在 `mmengine.hooks` 内部 `from mmengine.hooks import ...`）。

### 2. 显式导出、领域 Builder 与组件扩展

**解析规则**：`build_from_config(cfg, search_paths)` 取出 `type`，按 `search_paths` 顺序在 explicit catalog 中查找，剩余字段作为构造参数。catalog 只暴露 package `__all__` 中声明且真实存在的符号，并检查重复名。同名冲突由 search_paths 顺序决定。

**各领域 builder（`utils/builder.py`）**：

| builder | 搜索的 catalog |
|---|---|
| `build_model`（顶层） | `models.detectors` → `models.mot` → `models.vis` → `models.reid` |
| `build_detector` / `build_backbone` / `build_neck` / `build_loss` | 对应同名包 |
| `build_head` | dense_heads、seg_heads(+panoptic_fusion_heads)、roi_heads 及其 bbox/mask/roi_extractors/shared_heads |
| `build_tracker` / `build_tracking_head` / `build_reid` | trackers / tracking_heads / reid |
| `build_taskutils` | task_modules 的 assigners / coders / prior_generators / samplers / tracking |
| `build_dataset` / `build_transform` / `build_sampler` | `datasets`；`datasets.transforms` + `mmcv.transforms`；`mmengine.dataset` + `datasets.samplers` |
| `build_evaluator` | `evaluation.metrics` + `evaluation.evaluator` |
| 调度器 / Hook / Visualizer | `mmengine.optim` catalog；`runtime.task_hooks`（未命中回退 MMEngine `HOOKS`）；`visualization` |

**新增组件步骤**：

1. 在合适的包中实现（如 `models/backbones/my_backbone.py`），模型组件内部用领域 builder 构建子模块（`build_backbone(...)`、`build_head(...)`），**不要用 `MODELS.build()` / `@MODELS.register_module()`**。
2. 在该包 `__init__.py` 中导出并加入 `__all__`。包有两种写法，照所在包的已有风格：
   - 直接导入：`from .my_backbone import MyBackbone` + `__all__`；
   - 懒加载：在 `_MODULES = {'MyHook': 'my_hook'}` 中登记（`__all__ = list(_MODULES)`，通过 `load_lazy_export`），见 `runtime/task_hooks/__init__.py`、`evaluation/metrics/__init__.py`。
3. 新建一类组件包时：在 `backends/catalog_tables.py` 的 `PYTORCH_CATALOG_MODULES`（以及需要时的 `JITTOR_CATALOG_MODULES`）中登记逻辑包名，并在 `utils/builder.py` 添加/扩展对应的 `build_*` 的 search_paths。
4. 需要 Jittor 支持时，在 `models_jt/` 对应位置实现同名类；Jittor 的 transforms 位于 `datasets/numpy_transforms.py`。
5. 在 `configs/` 下添加可复现配置（继承 `_base_`）。

顶层模型需满足 MMEngine `BaseModel` 契约：`forward(inputs, data_samples, mode)` 支持 `'loss'`（返回 loss dict）、`'predict'`（返回填充预测的 DataSample）、`'tensor'`（原始输出）；`train_step` / `val_step` / `test_step` 由基类提供。

### 3. 训练循环、运行状态与 Hook 接入位置

```text
train.py main():
  Config.fromfile → setup env/distributed/device → work_dir/logger/seed
  → build_model (+init_weights, 恢复时跳过) → DDP wrap
  → build datasets/dataloaders → optim_wrapper + param_schedulers → hooks → RuntimeContext
  → before_run → resume/load(after_load_checkpoint) → before_train → loop.run() → after_train → after_run
每个 iter（runtime/loops.py: run_train_step）：
  before_train_iter → model.train_step(data_batch, optim_wrapper) → 写 message_hub(train/*, train/lr) → after_train_iter
验证（ValLoop）：model.val_step → process_eval_batch → evaluator.evaluate → after_val_epoch
```

- **RuntimeContext**（`runtime/context.py`）是 hook 中的 `runner`：持有 `model, cfg, work_dir, logger, message_hub, optim_wrapper, param_schedulers, train/val_dataloader, epoch, iter, max_epochs/max_iters, hook_manager`，并提供 `save_checkpoint()`。
- **改单步训练逻辑**：优先在模型的 `loss()` / `train_step()` 中改，而不是改 loop。
- **加周期性行为**（切换 pipeline、EMA、可视化、检查等）：写一个 Hook 放进 `runtime/task_hooks/` 并导出，在 config `custom_hooks=[dict(type='MyHook', priority='NORMAL', ...)]` 中启用。Hook 方法签名与 MMEngine 一致（`before_train_iter(self, runner, batch_idx, data_batch)` 等）。
- 修改 loop / context 时注意：两个训练循环与 `test.py: run_test` 都需要同步考虑；checkpoint 字段增减要同时改 `save_checkpoint` 与 `train.py: maybe_resume_or_load`。
- 后端相关的张量/设备/分布式/checkpoint 操作应通过 `backends` 统一接口（`backends.to_device`、`backends.load_checkpoint` 等），不要在 runtime 中直接写死 torch 调用。

### 4. 修改后的验证步骤与问题反馈要求

仓库目前没有提交自动化测试套件，修改后请至少按以下顺序验证（从轻到重）：

1. **导入 / 构建**：`python -c "from mmengine.config import Config; from utils.builder import build_model; m = build_model(Config.fromfile('<cfg>').model); print(type(m))"`
2. **单步训练**：用小数据或改小 `max_epochs/max_iters`、`val_interval` 的临时 config 跑 `train.py`，确认 loss 正常下降、无 NaN。
3. **评估**：`test.py` 跑通并输出指标。
4. **恢复**：用保存的 ckpt 跑 `--resume-from`，确认 epoch/iter 正确接续。
5. 若触及 Jittor 或共享代码（`backends/`、`runtime/`、`datasets/`、`structures/`），还需在 `GROKDET_BACKEND=jittor` 下做同样检查。
6. 改动 import 结构后，确认没有引入循环导入（`python -c "import <修改的模块>"` 能单独导入）。

**AI 助手工作约定**：

- 优先做最小、局部的修改；不要大规模重构 vendored `mmcv/`、`mmengine/`，确需修改时保持上游接口兼容并在说明中注明。
- 不要重新引入 Registry 注册式组装、`custom_imports` 或隐式扫描；代码中被注释掉的 `#@MODELS.register_module()` / `#from mmdet.registry import MODELS` 是迁移遗留，不要恢复。
- 不要修改与任务无关的 configs；新实验用新 config 继承。
- 遵循已有代码风格（PEP 8、单引号为主、显式报错信息说明原因与修复方式）。
- 不要提交 `work_dirs/`、`data/`、`checkpoints/`、`*.pth`、编译产物。

**反馈问题时请提供**：完整命令、所用 config、后端（PyTorch/Jittor）及版本、Python/CUDA/GPU 信息、完整报错堆栈或 `train.log` 相关片段、复现所需的最小改动；对 MMDet 继承方法的结果问题，请说明是否已与原版 MMDetection 对照。
