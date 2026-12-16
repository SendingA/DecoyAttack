# 任务内结果核验

在项目根目录运行以下命令即可用快照单独验证任务内结果。验证只用 Python 标准库。

```bash
PYTHONPATH=src python3 -B -m unittest discover -s tests -p 'test_taskwise.py'
```

`src/vladecoy/taskwise.py` 的 `build(raw_root, output)` 读取 `data/raw` 内六份历史报告及其引用的 950 份评估摘要，导出 `episodes.csv` 和 `metrics.csv`。先核验历史 SHA-256，再检查模型、原生渲染、0 次评估更新、完整回合及实际执行步数。每个候选与同任务同编号的原纹理 decoy 逐一比对 benchmark、初始物理状态、完整物理状态三项哈希。缺失、重复、截断、物理状态不符或结果表不一致均会中止。历史报告中重复引用的对照只记一次。

| suite | 数据来源（各自 runs 下） | 条件数 | 独立记录 |
|---|---|---:|---:|
| Spatial | tex3d_runtime 的 `spatial_seed_only_all10_20261021_01` | 4 | 2,000 |
| Object | tex3d_runtime 的 `object_seed_ablation_all10_20261021_01`，DecoyAttack 的 `object_native_seed_only_all10_20261024_01` | 8 | 4,000 |
| Goal | DecoyAttack 的 `goal_native_seed_all10_20261024_02` | 3 | 1,500 |
| Long | DecoyAttack 的 `long_native_seed_all10_20261024_01`，tex3d_runtime 的 `long_all10_full_phase_1000_20261117_01` | 4 | 2,000 |

每个条件有 10 个任务，每任务 50 个初态。共 9,500 条记录，其中 2,000 条为 clean_decoy（场景内已有新增黑碗），7,500 条为候选。无 decoy 的原始场景另列。Spatial Task 0 与 Task 1–9 的摆放协议不同，全套结果仅作描述性汇总。Object 无前缀的 full_phase 与 refresh 使用 B 组同 suite seed，A 组使用历史 Spatial seed，C 组使用原纹理。除 Long 单列的 full_phase_1000，任务适应均为 100 次更新。Goal 和 Long 没有纳入 seed_only 对照。

`metrics.csv` 给出 627 行任务与 suite 级计数。任务编号为 all 的行把十任务的分子与分母分别相加。train 按编号 0–9、heldout 按 10–49 区分，这里的 train 指预设训练范围，部分初态并未实际提供梯度帧。ASR 分母为原纹理 decoy 成功数，分子为其中候选失败的配对数。分母为零时保留空值。recovery_n 记录原纹理失败且候选成功的配对数。重算结果对照了 667 个历史统计分组，其中包含重用的 Long 对照及 Object 的两套历史汇总口径。Object seed_only 的分层值由逐回合记录补算，历史表只给出全 50 个状态汇总。该验证覆盖保存的原生评估证据，不执行新的模型推理。
