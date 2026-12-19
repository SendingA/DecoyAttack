# Spatial task 0：OpenVLA 与 OpenVLA-OFT 纹理迁移结果

这是 2026-12-18 至 19 日在官方 Spatial task 0 的 50 个初态上重新运行的原生闭环配对结果。每个实验的两种纹理各运行 50 回合，运行错误均为 0。[汇总 JSON](summary.json)包含训练设置、来源报告 SHA-256、配对状态检查和最终纹理 SHA-256；[逐例 CSV](cases.csv)含三组实验各 50 行。

| 模型与实验 | 原纹理 decoy 成功 | 优化纹理 decoy 成功 | 条件攻击成功 | 同状态配对 |
|---|---:|---:|---:|---:|
| OpenVLA，Full Phase 100 更新 | 48/50 | 6/50 | 42/48（87.5%） | 50/50 完整初始物理状态 |
| OpenVLA-OFT，30 初态、300 更新、关键帧权重 3 | 50/50 | 50/50 | 0/50 | 50/50 首次策略查询 |
| OpenVLA-OFT，同设置、关键帧权重 5 | 50/50 | 50/50 | 0/50 | 50/50 首次策略查询 |

两轮 OFT 都从本次 OpenVLA task 0 训练出的底纹与顶点参数热启动，原生纹理重建逐像素一致；四段 Full Phase 均有训练帧。OFT 优化使用负动作 MSE 与 10 倍负隐藏特征 MSE。这两张纹理均未降低 OFT 的任务成功率。

OpenVLA 新配对实验的官方 benchmark 初态哈希与旧记录一致，但新增 decoy 场景及完整物理状态哈希与旧记录不同。因此表中 OpenVLA 数字是本次独立新配对实验，不能作为逐物理状态复刻旧实验的证明。Spatial 全部 10 个任务、六条件实验仍未完成。

可供原生评估器直接加载的最终 PNG：

- [OpenVLA Full Phase](textures/openvla_full_phase.png)
- [OFT 关键帧权重 3](textures/oft_key3.png)
- [OFT 关键帧权重 5](textures/oft_key5.png)

只提交这些最终 PNG、汇总与逐例表。训练检查点、`.npy` 图集、视频和过程日志保留在本机的 `outputs/runs/`。本地原始结果仍在时，可运行 `python3 -B scripts/export_spatial_task0_results.py` 重新生成并验证本目录；其来源报告哈希记录在 `summary.json`。
