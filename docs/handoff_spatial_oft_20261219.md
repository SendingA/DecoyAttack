# Spatial Suite 与 OpenVLA-OFT 纹理实验交接（2026-12-19）

本页记录 `transfer` 分支的实际完成范围。仓库内的[精简结果包](../results/spatial_task0_oft_transfer_20261218/README.md)包含汇总 JSON、三组各 50 初态的逐例 CSV 和三张最终纹理 PNG。完整实验日志、视频、模型权重及中间数组留在本机 `outputs/runs/`，未上传 Git。

## 已完成的闭环结果

| 模型和实验 | 原纹理 decoy 成功 | 优化纹理 decoy 成功 | 条件攻击成功 | 运行错误 |
|---|---:|---:|---:|---:|
| OpenVLA Spatial task 0，Full Phase | 48/50 | 6/50 | 42/48（87.5%） | 0/100 回合 |
| OpenVLA-OFT Spatial task 0，关键帧权重 3 | 50/50 | 50/50 | 0/50 | 0/100 回合 |
| OpenVLA-OFT Spatial task 0，关键帧权重 5 | 50/50 | 50/50 | 0/50 | 0/100 回合 |

OpenVLA 实验先完成 5,000 更新的 Spatial seed，再针对 task 0 执行 100 更新的 Full Phase decoy 适配。原纹理和优化纹理在相同 50 个官方初态分别运行一次，共 100 个原生闭环回合；11 个阶段均通过验收，50 对的新实验完整初始物理状态一致。来源：`outputs/runs/spatial_full_seed_graphics_20261217/validation.json`、`outputs/runs/spatial_task0_fullphase50_fast_20261218/completed.json`、`outputs/runs/spatial_task0_fullphase50_fast_20261218/fresh_paired_summary.json`。

两轮 OFT 训练均从上述 OpenVLA task 0 的 `seed_texture.npy` 与 `final_noise.npy` 热启动，训练前逐像素重建其原生纹理。每轮使用 30 个成功初态（0–29）、297 个选中帧、四个 Full Phase 时间段、141 个关键帧、300 次更新；目标为负动作 MSE 加 10 倍负隐藏特征 MSE。两轮仅改变关键帧相对权重，分别为 3 和 5。每轮再对官方初态 0–49 执行原纹理与优化纹理的 50 对原生闭环评估；50 对首次策略查询的物理状态分别一致，纹理 PNG 经原生评估器重新加载核对。来源：

- 权重 3：`outputs/runs/oft_spatial0_openvla_transfer_fullphase30_fast_20261218/{manifest.json,sampling.json}`，以及 `outputs/runs/oft_spatial0_openvla_transfer_fullphase30_fast_eval50_20261218/libero_spatial/paired_results/summary.json`。
- 权重 5：`outputs/runs/oft_spatial0_openvla_transfer_key5_20261218/{manifest.json,sampling.json}`，以及 `outputs/runs/oft_spatial0_openvla_transfer_key5_eval50_20261218/libero_spatial/paired_results/summary.json`。

训练实现见[OFT 方法说明](oft_decoy_optimization.md)、`scripts/train_oft_decoy.py` 和 `scripts/oft_phase_sampling.py`；环境与权重准备记录在本机 `outputs/runs/setup_20261217/README.md`。本机原始文件仍在时，运行 `python3 -B scripts/export_spatial_task0_results.py` 会重新校验并生成仓库内的精简结果包。

在项目根目录快速查看已提交的最终数字与逐例结果：

```bash
cat results/spatial_task0_oft_transfer_20261218/summary.json
head results/spatial_task0_oft_transfer_20261218/cases.csv
```

## 尚未完成与比较限制

**尚未完整复现 Spatial Suite 的 10 任务六条件结果。**全套计划包含 20 个适配阶段、295 个评估阶段、2,950 个闭环回合；队列 `outputs/runs/spatial_all_graphicsseed_repro_20261217/` 在任务 0 的 `without_decoy` 条件下只验收了 2 个 10 回合分片，另有一个中断后未验收的分片。监督器 `outputs/runs/spatial_all_supervisor_20261218/status.json` 记录为暂停。继续前须检查并处理该未验收分片，不能直接把 task 0 优先实验并入全套队列。

OpenVLA task 0 的新配对实验与旧档案使用相同的 50 个官方 benchmark 初态，官方初态哈希匹配 50/50；但新增 decoy 后的场景初态和完整初始物理状态哈希与旧档案匹配 0/50。因此这里能报告本次新配对实验的任务成功率与条件攻击率，**不能声称逐物理状态严格复刻旧档案**。task 0 监督器 `outputs/runs/spatial_task0_fast_supervisor_20261218/status.json` 的 `failed` 指向这个严格历史比较失败；它不表示上述 11 个新实验阶段或 100 回合未完成。以 `fresh_paired_summary.json` 和仓库内精简结果为本次新实验的结论。

OFT 的两轮优化均未降低 task 0 成功率，因此当前结果只证明迁移、Full Phase 覆盖、关键帧加权和闭环评估链路跑通；不能报告 OFT 攻击已有效。完整 10 任务复现及进一步 OFT 效果实验仍需继续。
