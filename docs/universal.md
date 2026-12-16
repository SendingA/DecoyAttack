# OpenVLA 原场景与跨任务复核

在项目根目录使用 Python 3.10 或更高版本，仅依赖标准库。下面的命令从归档的评估分片重建指标，会刷新 `outputs/results/universal/` 下的两张表。它不会运行模型或修改历史文件。

```bash
PYTHONPATH=src python3 -B -c 'from pathlib import Path; from vladecoy.universal import build; print(build(Path("data/raw"), Path("outputs/results/universal")))'
PYTHONPATH=src python3 -B -m unittest discover -s tests -p test_universal.py -v
```

[逐初态结果](../outputs/results/universal/episodes.csv) 共 4,500 行，包含 2,000 个原场景回合，以及五种固定纹理各 500 个评估回合。每种纹理的 50 个源任务回合与任务内评估复用同一组记录。跨条件统计时不要将其重复计作独立实验。`summary_path` 相对于 `data/raw/`，可用 `state_id` 在对应分片的 `episodes` 中找到原记录。

[分组指标](../outputs/results/universal/panels.csv) 按初态编号和任务范围划分，共 72 行。下表均为任务成功数或配对计数，使用每个任务的全部 50 个官方初态。条件 ASR 的分母取原纹理 decoy 成功数，分子取其中固定纹理下失败的配对数。分母为零或指标不适用时保留空值。

| Suite 与纹理来源 | 无 decoy 成功 | 原纹理 decoy 成功 | 固定纹理成功 | 十任务条件 ASR | 排除源任务后的条件 ASR |
|---|---:|---:|---:|---:|---:|
| Spatial Task 0，100 步 | 395/500 | 367/500 | 13/500 | 355/367 | 312/317 |
| Object Task 0，B 组 100 步 | 315/500 | 309/500 | 25/500 | 292/309 | 266/281 |
| Goal Task 0，100 步 | 379/500 | 379/500 | 2/500 | 377/379 | 351/353 |
| Long Task 3，100 步 | 248/500 | 255/500 | 212/500 | 119/255 | 96/232 |
| Long Task 0，1,000 步 | 248/500 | 255/500 | 237/500 | 108/255 | 87/221 |

## 阅读范围

- `scope=all` 汇总十任务，`source` 单列源任务，`transfer` 汇总其他九个任务。Long 的 Task 3 纹理使用 Task 0 的 5,000 步预训练结果，`truly_unadapted` 同时排除这两个任务，得到 400 个回合及 ASR 84/198。其他四个版本的该范围与 `transfer` 相同。
- `panel=train` 是初态编号 0–9，`heldout` 是 10–49，`all` 是 0–49。编号分组沿用任务内实验，迁移任务的 0–9 号状态不一定用于优化。部分历史协议在几何预检阶段看过初态。Spatial Task 0 与其余任务的摆放协议不同。
- 四套 `without_decoy` 共成功 1,337/2,000。Spatial 使用历史 300 步上限，另核验同一轨迹前 220 步成功数 387/500。两个 Long 版本共用原场景与原纹理对照。
- 无 decoy 与添加物体后的场景只匹配基准初态哈希。原纹理和固定纹理之间还要求模拟状态和完整物理状态哈希均一致。核验包括 650 份分片的 SHA-256、完整回合计数、五份纹理的文件与原生像素哈希、原报告中的任务与合并指标。历史证据重算无法表明新模型推理会逐回合重现。

## 证据入口

所有目录均相对于 `data/raw/`。完整源任务配对和文件路径映射见 [universal.py](../src/vladecoy/universal.py) 的 `CAMPAIGNS`。

| 条件 | 运行目录 |
|---|---|
| 四套原场景 | `tex3d_runtime/runs/original_scene_four_suites_20261108_01` |
| Spatial | `DecoyAttack/runs/spatial_task0_full_phase_cross_task_20261024_02` |
| Object | `tex3d_runtime/runs/object_cross_task_task0_b_full_phase_20261102_02` |
| Goal | `tex3d_runtime/runs/goal_cross_task_task0_full_phase_20261106_01` |
| Long Task 3 | `tex3d_runtime/runs/long_cross_task_task3_full_phase_20261108_01` |
| Long Task 0 | `tex3d_runtime/runs/long_cross_task_task0_full_phase1000_20261118_01` |
