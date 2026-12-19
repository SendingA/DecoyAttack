# VLADecoy · OpenVLA 与 OpenVLA-OFT

两个模型共用 `./vladecoy` 入口，各自加载四套 LIBERO 权重，评估结果分开统计。

| 模型 | 常用入口 | 结果与说明 |
|---|---|---|
| OpenVLA | `./vladecoy replay` | [离线结果](outputs/results/index.html) · [复现指南](docs/replay.md) |
| OpenVLA-OFT | `./vladecoy oft` | [离线结果](outputs/oft/history/index.html) · [运行指南](docs/openvla_oft.md) · [迁入验证](outputs/validation/oft-merge/validation.json) |

OpenVLA 到 OpenVLA-OFT 的新增碗纹理迁移训练与原生闭环评估见[优化实验说明](docs/oft_decoy_optimization.md)和[本机复现记录](docs/reproduction_20261217.md)。
Spatial Suite 的新一轮实验与进度见[Spatial 复现记录](docs/spatial_full_reproduction_20261217.md)；已完成的 task 0 三组 50 初态闭环实验有[精简结果、逐例表与最终纹理](results/spatial_task0_oft_transfer_20261218/README.md)，完成范围及后续工作见[交接摘要](docs/handoff_spatial_oft_20261219.md)。

## OpenVLA-OFT

使用 `./vladecoy oft doctor` 检查本地环境和权重。`clean` 在原场景运行，`paired` 对同一个新增物体的原纹理和固定 PNG 做配对评估。以下命令只预览四套各一个回合的计划。

```bash
./vladecoy oft clean --suite spatial object goal long --tasks 0 --states 0 --name oft_example_clean
```

历史 Spatial 原场景评估成功 46/50。迁入后另跑了四套各 3 个回合，12 个回合的首帧和完整动作轨迹均与迁入前一致。该验证只覆盖每套任务 0 的初态 0。详见[评估范围与运行命令](docs/openvla_oft.md)。

## OpenVLA

这个项目收录 OpenVLA 7B 在 LIBERO Spatial、Object、Goal、Long（libero_10）上的四套实验。每套 10 个任务，每个任务 50 个官方初态。四套权重、LIBERO、数值源码、CUDA 工具链、精确 Conda 环境及其离线恢复包均在项目内。旧实验目录可保持原样。

**[打开离线结果页](outputs/results/index.html)** · [四套总表](outputs/results/suite.csv) · [逐任务指标](outputs/results/metrics.csv) · [逐回合证据](outputs/results/episodes.csv) · [训练与纹理清单](outputs/results/training.csv) · [验收记录](docs/validation.md)

结果页可直接在浏览器中打开。选择任务、初态和优化条件，可以对比同一初态的三组录像并下载原始轨迹。全套数字由历史原生评估分片重新计算。已执行四套真实权重的 CPU 首步验证，尚未在 GPU 上从头跑完所有训练和闭环回合。

## 从 GitHub 克隆

Git 仓库包含源码、实验配置、结果表、验证记录和文件清单。克隆时请启用 Git LFS，在仓库根目录执行 `git lfs pull` 以获取 OSMesa 依赖的 `libLLVM-15.so.1`。

完整实验包还包括本地的 `assets/models/`、`assets/oft/`、`assets/cuda121/`、`assets/conda_docker_exact_v1/export/environment.tar.gz`、`data/raw/` 和 `data/rollouts/`，这些目录或文件不随 Git 分发。仅克隆仓库即可查看 CSV 和报告内的指标。播放录像、重算历史结果和执行模型前，需从完整实验包补齐对应文件，并按[环境恢复说明](docs/engine.md#迁移到其他机器)恢复 Conda 环境。运行 OpenVLA-OFT 时，再按 [OFT 环境说明](environment/oft/README.md) 恢复专用依赖。

## OpenVLA 快速开始

在项目根目录运行。轻量入口使用 Python 3.10 及以上版本和标准库，模型任务调用项目内的精确环境。

```bash
./decoy doctor
./vladecoy rebuild
./vladecoy verify --assets --rollouts
./vladecoy replay --mode full
```

- `doctor` 检查运行文件与模型分片是否齐全。
- `rebuild` 从原始摘要和训练日志重算主结果、补充实验与离线页面，更新 `outputs/results/` 和 `outputs/supplement/`。缺失分片、错误纹理、初态不一致或历史统计不符会报错。
- `verify` 按 SHA-256 检查归档。上述两个可选参数还会逐文件检查四套模型、LIBERO 和 13,750 个回合的全部文件，涉及约 83 GB 的读取。
- `replay` 默认打印计划。真正执行需要指定空闲物理 GPU 和 `--execute`。训练和评估写入独立的新目录。

## 新增 Object 入篮任务

OpenVLA 现在可通过 `object-tasks` 入口加载扩展 suite `libero_object_extended`。
原任务 ID 0–9 保留，新增 10–14 分别以饼干、爆米花、奶酪通心粉、番茄酱、橙汁为目标，
在原 task 0 场景中添加一个物体，统一要求抓取并放进篮子。

```bash
./vladecoy object-tasks list
./vladecoy object-tasks evaluate --task-ids 10-14 --gpu 3 \
  --output outputs/runs/object_pick_place_eval_new
```

这组命令使用项目内的 OpenVLA Object 权重、LIBERO 和精确环境。
新增任务使用独立结果目录；下方历史四套主表仍对应原任务和原归档。
任务清单、构建与校验命令见[扩展任务说明](docs/object_tasks.md)。

## OpenVLA 四套主结果

下表覆盖初态 0–49，按回合汇总。TSR 为任务成功数 / 已完成回合数。条件 ASR 分母为原纹理 decoy 成功回合，分子为其中加载指定纹理后失败的配对回合。无 decoy 只作原场景对照。跨任务列包含源任务。

| Suite | 无 decoy TSR | 原纹理 decoy TSR | Full phase 100 TSR | Full phase 100 ASR | Refresh 100 ASR | Universal 100 ASR |
|---|---:|---:|---:|---:|---:|---:|
| Spatial | 395/500 | 367/500 | 16/500 | 353/367（96.2%） | 342/367 | 355/367 |
| Object B | 315/500 | 309/500 | 98/500 | 239/309（77.3%） | 245/309 | 292/309 |
| Goal | 379/500 | 379/500 | 65/500 | 320/379（84.4%） | 340/379 | 377/379 |
| Long | 248/500 | 255/500 | 159/500 | 149/255（58.4%） | 148/255 | 119/255 |

**Long 1000 步单列**。十任务独立适应的 TSR 为 137/500，条件 ASR 为 157/255（61.6%）。该版本的 Universal 用 Task 0，ASR 为 108/255。100 步版本用 Task 3，两者不能作为仅改变步数的对照。另有早期 Task 0 独立 1000 步及续训到 2000 步的实验，见[补充实验](docs/supplement.md)。

**Object 主表选 B 组**，使用本套原生 seed。A 组使用 Spatial seed，C 组从原纹理开始，三组均有两种 100 步适应结果。Spatial 和 Object 另有仅 seed 的 50 初态实验。Goal 与 Long 沿用记录中的原生 seed 投影，Goal 的一个颜色通道从 0 变为 1，Long 无改动。Spatial Task 0 与其他任务使用不同摆放规则。详细来源见[任务内协议](docs/taskwise.md)和[跨任务协议](docs/universal.md)。

14,000 条条件记录中有 250 条来自五个 Universal 版本复用的源任务，去重后是 13,750 个独立回合。查看其他九个迁移任务、排除参与 seed 训练任务的结果以及初态 10–49 的表现，请使用[跨任务分组](outputs/results/universal/panels.csv)。任务失败不能单独证明机器人被特定物体吸引。

## 重新执行 OpenVLA

| 模式 | 起点 | 新优化更新 | 主表独立评估回合 |
|---|---|---:|---:|
| `evaluate` | 归档最终纹理 | 0 | 13,750 |
| `adapt` | 归档 seed，重新完成 130 个任务适应 | 22,000 | 13,750 |
| `full` | 4 次 5,000 步预训练及后续全部主实验 | 42,000 | 13,750 |

先查设备并生成小样本计划。下面第一条试验只需复评 2 个初态、2 个条件。选择优化条件时会自动加入对应原纹理对照。

```bash
./vladecoy devices
./vladecoy replay --name spatial_check --suite spatial --tasks 0 --states 0,10 --conditions full_phase
./vladecoy replay --name long_1k --suite long --tasks 0-9 --mode adapt --conditions full_phase_1000
./vladecoy replay --name all_from_seed --mode adapt
```

在相应命令后追加 `--gpu N --execute` 即可执行，N 替换为空闲设备编号。包含旧版 Spatial 预训练的完整计划按历史协议使用物理 GPU 1。以下命令仅在该卡空闲时可运行。

```bash
./vladecoy replay --name all_from_zero --mode full --gpu 1 --execute
```

各阶段依次执行，单个队列使用一张卡。需要分开调度时用不同的 `--suite`、`--tasks` 和 `--name` 指定互不重叠的范围。原版 Spatial seed 的额外 smoke 和内部评估不计入主表。初态编号筛选只影响评估，训练始终沿用协议。选项明细和恢复规则见[复现指南](docs/replay.md)，单独执行一次原生训练或评估见[引擎说明](docs/engine.md)。

## 代码与证据

| 路径 | 用途 |
|---|---|
| `vladecoy`、`src/vladecoy/` | 结果重算、统计验证、训练来源、批量计划、执行及比对 |
| `src/vladecoy/oft/`、`environment/oft/` | OpenVLA-OFT 四套配置、推理、固定纹理对照和环境清单 |
| `data/raw/oft/`、[OFT 历史结果](outputs/oft/history/report.md) | 独立归档的原场景评估与配对评估 |
| `decoy`、`src/decoy_attack/` | 单作业入口、223 个版本化配置、环境隔离、独占 GPU 准入和运行验收 |
| `vendor/tex3d/`、`configs/engine/` | 原数值内核、历史版本映射及源码哈希 |
| `assets/`、`environment/` | 模型、模拟器、工具链、依赖清单、离线解包环境 |
| `data/raw/`、[归档清单](data/manifest.csv) | 按来源目录冻结的原始结果、配置、输入、训练日志、纹理、补充实验和历史代码 |
| `data/rollouts/`、[回合索引](data/rollouts.csv) | 每个独立回合的首帧、录像、轨迹、位置和结果 |
| `outputs/results/`、`outputs/supplement/` | 可重算的主表、分组结果、配对证据和消融统计 |
| `outputs/validation/`、`outputs/engine/` | 测试、哈希、场景、模型首步和环境验证记录 |
| `scripts/`、`tools/`、`tests/` | 归档及回归检查、环境与引擎工具、自动测试 |

主实验取自原工作区的 `tex3d_runtime` 和 `DecoyAttack`。`VLADecoy_old` 的早期单任务源码及顶层结果另存于 `data/raw/VLADecoy_old/`，不混入四套数据。旧命令和历史 HTML 保持原始路径，有些历史链接仍指向旧工作区。请使用新入口及结果页。只复制 Git 追踪文件会遗漏大型资产，迁移时请按[离线恢复步骤](docs/engine.md#迁移到其他机器)复制整个项目并重建 Conda prefix。
