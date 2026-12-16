# 从历史结果到新的模型运行

## 选择复现范围

`./vladecoy replay --help` 提供全部参数。`--suite` 支持一个或多个短名，`--tasks` 和 `--states` 支持逗号及闭区间。`--conditions` 只选已有条件，不会把没有运行过的组合补成失败。选多个 suite 时，各自仅保留适用条件。加 `--json` 查看所有作业、来源分片、状态列表及配置哈希。

```bash
./vladecoy replay --mode evaluate --suite spatial object --conditions seed_only full_phase refresh --states 10-49
./vladecoy replay --mode adapt --suite object --tasks 0,6 --conditions A_full_phase full_phase C_full_phase
./vladecoy replay --mode adapt --suite long --tasks 1-9 --conditions universal_1000
./vladecoy replay --mode full --suite goal --tasks 0 --states 0 --conditions full_phase --json
```

- 前两条分别比较两套现成纹理及 Object 三种不同起点。凡有候选纹理均重新执行配对的原纹理对照。
- 第三条从 Long 的归档 seed 在 Task 0 训练一次 1000 步，复用到 Task 1–9。第四条会规划 Goal 预训练、整数投影、任务内适应和配对评估。
- 选择跨任务条件时，源任务对应的评估只执行一次。若同时包含任务内结果，两个统计标签引用同一份新摘要。源任务以外的所有任务使用该源任务的最终纹理。
- `--mode full` 从已训练的四套 OpenVLA 权重开始，重做 decoy 纹理优化。没有训练 OpenVLA 基础模型，也没有把探索性或中断的历史作业加入主表队列。

## 输出和续跑

只有显式 `--execute --gpu N` 才会启动模型。设备繁忙或 UUID 不符时拒绝启动，不自动切换设备。运行前要保证有足够的可用存储空间。队列分片与训练会保存独立的数值源码、输入哈希、原始摘要及录像。每个新队列应使用唯一名称，例如 `--name long_replay_01`。

运行目录为 `outputs/runs/<name>/`。下列文件可用于判断完成度。

| 文件 | 含义 |
|---|---|
| `plan.json` | 完整计划、参考表哈希、已归档输入文件的哈希 |
| `completed.json` | 已验收的作业与输出摘要，任务完成时原子更新 |
| 各阶段的 `validation.json` 或 `proof.json` | 独立验收记录。普通阶段另有 `launcher_status.json` 和 `console.log` |
| `episodes.csv`、`metrics.csv` | 新回合与重新配对的指标 |
| `historical_metrics.csv` | 完全相同筛选范围的历史指标，避免用子集对比全量 |
| `comparison.csv`、`comparison.json` | 每个条件和初态的历史与新结果、执行步数及差异计数 |

在作业之间暂停或 GPU 准入被拒绝时，使用同一命令追加 `--resume`。程序锁定队列、核对计划和已验收产物，从未执行的下一阶段开始。不接受更改范围后复用同一目录。若中断时已产生未验收阶段，程序会停在该目录并报告名称。先检查日志，保留原始记录，改用新名称单独重跑受影响的范围。单个数值训练不做中途参数恢复，也不自动重复运行后挑选结果。

比对器要求同条件的三项初态哈希与历史相同。原纹理和候选纹理之间重新检查物理状态，ASR 用本次控制组的成功数作为分母。状态错位、回合截断和不完整分片会报错。成功标志或步数存在差异时生成 `different` 报告并返回退出码 1，执行或数据错误返回 2。匹配条件限于上述字段，不保证所有浮点动作和中间梯度均逐位相同。

## 来源与边界

`src/vladecoy/recipes.py` 确定每个条件的实际训练目录。Object B/C 的 Task 0 和 6 来自先导实验，其余八个任务来自后续全套实验。Long Task 8 的 1000 步训练只使用完成的第二次尝试。Spatial Task 0 原纹理初态 0–9 取自通过验收的重试。Spatial 的原场景、仅 seed 与迁移使用后期数值版本。Task 0、Task 0 原纹理和 Task 1–9 的任务内流程单独选择相应历史快照。

`data/manifest.csv` 的路径相对 `data/raw/`。`data/rollouts.csv` 的 path 相对 `data/rollouts/`，source 是原工作区相对路径。条件别名记录在 conditions 列。每个回合保留五个原始文件，分别为 `first_native.png`、`rollout.mp4`、`positions.json`、`trajectory.npz` 和 `result.json`。归档核验检查文件哈希、逐状态结果、NPZ 内部 CRC 和 PNG/MP4 文件头，未逐帧解码所有视频。

如需从原工作区重建快照，可在新项目副本中执行以下命令。日常使用不依赖这些原始目录。扩展快照时保留首份内容并检查现有哈希，避免实时进度文件的更新污染历史记录。

```bash
python3 -B scripts/snapshot.py .. --extend
./vladecoy rebuild
python3 -B scripts/collect_rollouts.py ..
./vladecoy verify --rollouts --assets
```

新建空快照时省略 `--extend`。旧运行中的缓存、重复源码、部分临时监控文件和未验收试跑录像不在主实验回合清单内。补充实验按各自记录核验，覆盖范围见[补充说明](supplement.md)。
