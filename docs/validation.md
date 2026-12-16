# 验收记录

**已复算全部四套主结果，尚未独立重跑完整 GPU 实验。** 下表将原始证据、重新执行的操作和检查范围分开。主表记录来自历史作业。所有新验证输出都在本项目中。

| 检查 | 观测结果 | 证据 |
|---|---|---|
| 数据与模型 | 18,057 个原始文件及 68,750 个回合文件按 SHA-256 核对通过。四个 checkpoint 的 16 个权重分片及 84 个基准文件符合历史摘要 | [文件核验](../outputs/validation/complete_integrity.json) |
| 恢复环境 | 项目内恢复 Python 3.10.10，183 个包、pip 依赖和 1,342 个冻结文件通过检查。四套历史源码导入检查通过 | [环境](../outputs/engine/environment_validation.json) · [源码](../outputs/engine/import_validation.json) |
| 任务内指标 | 950 份分片、9,500 条条件记录、667 个历史分组核对通过 | [重算报告](../outputs/results/verification.json) |
| 原场景与迁移 | 2,000 条原场景记录及 2,500 条固定纹理配对。核对 5 个版本的原生纹理和 72 个统计分组 | [跨任务分组](../outputs/results/universal/panels.csv) |
| 训练与纹理 | 4 个 seed 和 130 个任务适应，共检查 42,000 次更新。对照训练日志、采样状态、原生纹理和使用该纹理的评估摘要。三项 seed 导出或投影另行重做 | [训练清单](../outputs/results/training.csv) · [引擎](engine.md) |
| 原场景模拟器 | 2,000 个官方初态数据哈希一致。实际重建 40 个 Task 的 0 号初态并渲染，稳定后两类状态哈希均一致 | [原场景](../outputs/validation/simulator.json) |
| 新增 decoy 模拟器 | 40 个任务各重建 0 号初态的 clean 和 full_phase 两种条件。40 对物理状态匹配，纹理上传后 40 对 RGB 均变化 | [配对仿真](../outputs/validation/decoy_simulator.json) |
| CPU 模型 | 四套各自 Task 0、初态 0、无 decoy。重新渲染的首帧解码像素哈希与历史一致，7 维首动作 4/4 逐元素匹配，最大绝对差 0 | [模型输出](../outputs/validation/policy_cpu.json) · [动作比对](../outputs/validation/policy_comparison.json) |
| 批量复现 | 三种模式均生成全量计划。用原始分片作为比对器测试输入，14,000 条记录的成功标志、步数差异为 0，924 行指标一致。这项测试没有重新调用策略 | [队列回归](../outputs/validation/replay_check.json) |
| 补充结果 | 独立重算 327 行统计和 12 组渲染位移结果。已停止的实验保持部分完成，未填补缺失回合 | [补充说明](supplement.md) · [覆盖](../outputs/supplement/coverage.json) |
| 浏览与自动测试 | Chrome 遍历 924 行指标、20 种优化条件选择，核对 13,750 个录像路径。41 项 Python 测试通过，含损坏、重复、哈希错位、训练记录缺失和队列恢复用例 | [浏览器](../outputs/validation/browser.json) · [预览](../outputs/validation/results.png) · [测试日志](../outputs/validation/tests.log) |

## 未验证的部分

执行期间复查 8 张 GPU，均未通过原项目的独占准入检查，见[设备记录](../outputs/validation/gpus.json)。未在 GPU 上从头执行 42,000 次更新及 13,750 个独立闭环评估回合。正式验证要在空闲设备运行[完整队列](replay.md)，检查新生成的 `comparison.json`、`comparison.csv` 及同范围的两份指标表。模型单步相同不能预测所有后续动作，跨 GPU 和驱动的数值差异也可能改变轨迹。

CPU 不支持高效的原生 BF16。初次 BF16 首步诊断耗时过长，已停止本次诊断。后续用相同权重转为 FP32 完成单步检查，没有调整正式 GPU 配置。CUDA 原包保留了三条找不到目标的 libgfortran 内部链接，详见[工具链核验](../outputs/engine/verified_assets.json)。已检查编译器可启动和本地源码导入，尚无本次 GPU 编译与训练的验收证据。

## 重复运行检查

在项目根目录执行，模型与模拟器检查使用本地环境。浏览器检查依赖系统 Chrome 或 Chromium。

```bash
./vladecoy rebuild
./vladecoy verify --assets --rollouts
PYTHONPATH=src python3 -B -m unittest discover -s tests -v
python3 -B scripts/check_replay.py
python3 -B scripts/check_simulator.py
python3 -B scripts/check_decoy_simulator.py
python3 -B scripts/check_policy_cpu.py --precision fp32 --workers 2
python3 -B scripts/check_policy_cpu.py --compare-only
python3 -B scripts/check_report.py
```

更多细节见[CPU 场景核对](simulator.md)和[CPU 模型核对](policy_cpu.md)。
