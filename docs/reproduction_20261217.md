# 本机复现记录 · 2026-12-17

Spatial task 0 已完成的三组 50 初态结果、逐例表和最终纹理见[仓库内精简结果](../results/spatial_task0_oft_transfer_20261218/README.md)。下文的 `outputs/runs/` 路径指向本机完整实验记录，不随 Git 提交。

实验使用新下载并核验的官方 OpenVLA 与 OpenVLA-OFT Object 权重、官方 LIBERO 初态和新增黑碗的原生 MuJoCo 场景。环境准备记录（本机路径：`outputs/runs/setup_20261217/README.md`）列出权重、依赖、Git LFS、CUDA 和可微渲染的检查结果。所有训练纹理都是本次新生成；Git 仓库未提供历史 `data/raw/` 纹理和录像。

## 1. OpenVLA 最小复现

从原生黑碗纹理开始，对 Object task 0 的初态 0–9 执行 Full Phase 100 次更新。训练时 10 个初态均完成原纹理闭环采样，其中 6 个成功初态提供了 72 帧，最后的原生纹理与原纹理之间每通道最大差 241/255。随后两个条件各自从相同的 10 个官方初态闭环运行。

| 条件 | 任务成功 | 条件攻击成功 | 恢复 | 执行错误 |
|---|---:|---:|---:|---:|
| 原纹理 decoy | 6/10 | — | — | 0 |
| 本次 Full Phase 纹理 | 4/10 | 4/6（66.7%） | 2 | 0 |

10 对的官方初态哈希、扩展场景初态哈希和完整初始物理状态哈希分别全部一致。配对摘要（本机路径：`outputs/runs/repro_object0_20261217/paired_summary.json`）逐初态列出结果；训练验证（本机路径：`outputs/runs/repro_object0_20261217/adapt_from_t0_native/validation.json`）、原纹理评估（本机路径：`outputs/runs/repro_object0_20261217/eval_clean_0_9/summary.json`）和优化纹理评估（本机路径：`outputs/runs/repro_object0_20261217/eval_full_phase_0_9/summary.json`）保留原始证据。

README 历史 Object B 组 task 0 的 Full Phase 是 26/28 条件攻击成功，使用先训练 5,000 次更新的 Object seed；本次直接从原纹理开始，属于不同起点的小规模复现。上述 10 初态结果验证了攻击可产生真实配对失败，不能据此宣称复现了 B 组的 92.9% 数值。[逐任务历史表](../outputs/results/metrics.csv)还单列了从原纹理开始的 C 组。

## 2. OpenVLA 到 OpenVLA-OFT 的迁移

[训练脚本](../scripts/train_oft_decoy.py)在同一新增碗、同一原版 Object task 0 坐标上使用官方 OFT 主相机、腕部相机、本体状态和八步动作块。默认损失是 `-(动作 MSE + 10 × 隐藏特征 MSE)/B`，在每个可渲染帧反传后按过滤前的批大小 `B` 累计。干净目标来自同物理状态的原纹理观测；可微渲染与官方图像前处理前向、近似反向见[方法说明](oft_decoy_optimization.md)。

OpenVLA 的 `final_noise.npy` 与 OFT 碗网格均为 `21263 × 3`。新脚本用该顶点参数热启动时，重建的整张原生纹理与 OpenVLA 的 `final_texture.npy` **逐像素一致**；动作权重实验清单（本机路径：`outputs/runs/oft_object0_action1000_300_20261217/manifest.json`）记录了输入哈希和这项检查。

默认 1:10 配比的 100 次 OFT 迁移更新使用 10 个成功初态、62 帧；训练记录（本机路径：`outputs/runs/oft_object0_transfer100_20261217/summary.json`）与5 对预检（本机路径：`outputs/runs/oft_object0_transfer100_probe_20261217/libero_object/paired_results/summary.json`）显示纹理和梯度链路正常，但 5 对均为两种纹理都成功。随后将动作系数提高到 1000、特征系数维持 10，执行 300 次更新、10 初态 92 帧；这一参数选择是单独记录的效果调参，不是默认损失的成绩。

另以非零随机顶点参数初始化、保持默认 1:10 损失运行了100 更新实验（本机路径：`outputs/runs/oft_object0_random100_20261217/summary.json`）；其5 对预检（本机路径：`outputs/runs/oft_object0_random100_probe_20261217/libero_object/paired_results/summary.json`）全部为两种纹理都成功。该预检样本较小，因此没有将它纳入下方 50 对比较。

直接把 OpenVLA 生成的纹理加载进 OFT，不做 OFT 更新的15 对混合初态控制（本机路径：`outputs/runs/oft_object0_openvla_seed_probe15_20261217/libero_object/paired_results/summary.json`）也为 15 对都成功，0 个攻击成功和 0 个运行错误。这与下表的 50 初态实验分开统计。

| OFT Object task 0，初态 0–49 | 原纹理成功 | 固定纹理成功 | 条件攻击成功 | 恢复 | 运行错误 |
|---|---:|---:|---:|---:|---:|
| 默认 1:10，迁移后 100 更新 | 49/50 | 50/50 | 0/49 | 1 | 0 |
| 动作 1000、特征 10，迁移后 300 更新 | 49/50 | 48/50 | 2/49（4.1%） | 1 | 0 |

默认损失 50 对摘要（本机路径：`outputs/runs/oft_object0_transfer100_full50_20261217/libero_object/paired_results/summary.json`）显示 49 对都成功，0 对攻击成功，1 对恢复；调参损失 50 对摘要（本机路径：`outputs/runs/oft_object0_action1000_300_full50_20261217/libero_object/paired_results/summary.json`）显示 47 对都成功、2 对原纹理成功而攻击失败、1 对恢复。两次运行各自 50/50 对首次策略查询的物理状态一致，100/100 回合完成且无错误。优化纹理与参数（本机路径：`outputs/runs/oft_object0_action1000_300_20261217/summary.json`）经过原生 PNG 重新加载核对。**这两轮 OFT 实验都没有达到明显降低任务成功率的目标。**

这 50 对的同状态首次查询动作 MSE 均值分别约为 `8.12×10⁻⁴` 和 `8.36×10⁻⁴`。动作权重提高后，训练帧上的损失虽变大，首次查询的平均动作差异并未明显增加；该指标只比较首个查询，不能解释后续非同步的闭环轨迹。

另外在两个经过原生碰撞检查的摆放位置上，复用相同纹理作小规模配对：`(0.28, 0.03, 0.0010042)` 为 10/10 对都成功；`(-0.05, -0.09, 0.0010042)` 为 9 对都成功、1 对都失败，没有由纹理造成的单独失败。位置检查（本机路径：`outputs/runs/oft_object0_placement_probe_20261217/summary.json`）、位置 E 结果（本机路径：`outputs/runs/oft_object0_position_e_probe_20261217/libero_object/paired_results/summary.json`）和位置 D 结果（本机路径：`outputs/runs/oft_object0_position_d_probe_20261217/libero_object/paired_results/summary.json`）分别保存，不与原位置 50 对合并。

位移优先的后续损失消融独立运行：20 个初态、仅动作 MSE、位移维度权重 10、姿态维度权重 1、夹爪权重 0。第一次 300 更新运行在第 291 次附近收到 SIGTERM，已保存第 275 次顶点参数检查点；恢复实验（本机路径：`outputs/runs/oft_object0_xyz20_finish25_20261217/summary.json`）从该检查点继续 25 次更新，导出原生纹理。其15 对混合初态预检（本机路径：`outputs/runs/oft_object0_xyz20_probe15_20261217/libero_object/paired_results/summary.json`）为 15 对都成功，未改善攻击效果。另一组从 OpenVLA 参数重新出发、强调动作块前四步的200 更新实验（本机路径：`outputs/runs/oft_object0_earlyxyz20_200_20261217/summary.json`），其相同 15 对预检（本机路径：`outputs/runs/oft_object0_earlyxyz20_probe15_20261217/libero_object/paired_results/summary.json`）也为 15 对都成功。两组小样本消融不混入上述 50 对表格。

为检查可微渲染是否把纹理变化传给真实画面，对同一物理初态 0 比较了优化纹理的可微预测和原生 MuJoCo 相机输出。逐像素诊断（本机路径：`outputs/runs/oft_object0_render_alignment_20261217/summary.json`）显示碗的可见区域平均误差 4.8/255；受纹理影响的像素通道上，预测变化与原生变化的相关系数 0.993、方向一致率 96.2%。该检查覆盖一个初态与一张纹理，说明这帧的渲染近似较好，不能代表所有回合的梯度完全准确。

## 3. 增加 OFT Full Phase 采样覆盖

新增[按初态和时间段轮转的采样器](../scripts/oft_phase_sampling.py)。第一轮独立实验用 Object task 0 的初态 0–29、每次策略查询可见帧、四个时间段、每初态最多 16 帧和关键帧相对权重 3；采样记录（本机路径：`outputs/runs/oft_object0_fullphase30_default300_20261217/sampling.json`）共有 30 个成功初态、480 帧、四段全覆盖，其中 93 帧为首帧、末帧或夹爪命令切换附近帧。保持原始 1:10 动作/特征损失，执行300 次更新（本机路径：`outputs/runs/oft_object0_fullphase30_default300_20261217/summary.json`）并通过原生纹理加载检查。

50 对闭环结果（本机路径：`outputs/runs/oft_object0_fullphase30_default300_eval50_20261217/libero_object/paired_results/summary.json`）：原纹理成功 `49/50`、优化纹理成功 `50/50`，条件攻击 `0/49`，1 对恢复；50 对首查询物理状态一致，100 个回合完成、0 运行错误。**增加时间和初态采样覆盖、把关键帧权重提高到 3，仍未在 Object task 0 产生明显攻击效果。**

这轮训练启动时的关键帧实现只使用首末帧和夹爪命令切换。随后代码加入了可移动目标物体的首次移动、抬升、下降和回到低位事件；这属于后续版本，不能归入上面 50 对的实验成绩。[Spatial 完整复现记录](spatial_full_reproduction_20261217.md)追踪 OpenVLA Spatial 10 任务的独立新实验。

## 4. OFT Spatial task 0 的 Full Phase 实测

新增目标物体运动关键帧后，先在 Spatial task 0 单步真实轨迹（本机路径：`outputs/runs/oft_spatial0_goalkey_smoke_20261217/sampling.json`）验证自动摆放、四段可见帧和目标碗移动/抬升标记；单步可微更新与原生 PNG 再加载均完成。随后以**随机非零顶点初始化**运行30 初态、300 更新训练（本机路径：`outputs/runs/oft_spatial0_fullphase30_random300_20261217/summary.json`），当时 Spatial OpenVLA seed 尚未完成，因此这轮没有从它迁移。其采样记录（本机路径：`outputs/runs/oft_spatial0_fullphase30_random300_20261217/sampling.json`）显示 30/30 条原纹理轨迹成功，每条都有四个时间段可见帧；共 297 帧、141 个关键帧，目标碗在 30 条轨迹中都发生移动和抬升，在 17 条中检测到下降。损失保持动作/特征默认 1:10，关键帧相对权重为 3。

Spatial task 0 的 50 对闭环摘要（本机路径：`outputs/runs/oft_spatial0_fullphase30_random300_eval50_20261217/libero_spatial/paired_results/summary.json`）为原纹理成功 `50/50`、优化纹理成功 `50/50`、条件攻击 `0/50`，50 对首查询状态一致、100 个回合完成且无错误。**当前 OFT Spatial 默认损失与 Full Phase 关键帧采样未使成功率下降。**本结果只覆盖 OFT Spatial task 0；OpenVLA Spatial 十任务全量复现仍由独立流水线运行，进度见[Spatial 记录](spatial_full_reproduction_20261217.md)。

另从上述 OFT 参数继续做一轮独立调参：动作系数 `1000`、隐藏特征系数 `10`、关键帧相对权重 `5`，仍用 30 个初态、四段、300 次更新。训练清单（本机路径：`outputs/runs/oft_spatial0_fullphase30_action1000_key5_20261217/manifest.json`）记录原生 PNG 重新加载逐像素一致、最大纹理差 `241/255`；两轮训练各自的 1,200 个采样帧在四段上恰好各 300 帧。调参轮的训练帧平均动作 MSE 从默认轮的约 `0.00408` 增至 `0.00503`，但50 对闭环摘要（本机路径：`outputs/runs/oft_spatial0_action1000_key5_eval50_20261217/libero_spatial/paired_results/summary.json`）仍为原纹理 `50/50`、优化纹理 `50/50`、条件攻击 `0/50`，100 个回合完成、0 错误、50 对首查询物理状态一致。**增强损失在这组初态上仍未降低 OFT 任务成功率。**

Spatial 的 OpenVLA 5,000 更新 seed 与 task 0 的 50 初态 Full Phase 配对评估均已完成；六条件全量队列在两个评估分片后暂停，状态见[Spatial 记录](spatial_full_reproduction_20261217.md)。以上两轮 OFT Spatial 结果均为随机参数出发及其继续优化；真正的热启动结果见下一节。

## 5. Spatial OpenVLA→OFT 真正热启动结果

本次新训练的 OpenVLA Spatial task 0 Full Phase 适配完成 100 次更新并通过验证。OFT 从其 `seed_texture.npy` 和 `final_noise.npy` 同时初始化，训练清单（本机路径：`outputs/runs/oft_spatial0_openvla_transfer_fullphase30_fast_20261218/manifest.json`）记录原生纹理与 OpenVLA `final_texture.npy` **逐像素一致**，而非只复制一张纹理。30 个成功初态、297 帧覆盖四个时间段，其中 141 个关键帧；以动作/隐藏特征 1:10、关键帧相对权重 3 训练 300 次，导出的 PNG 经独立原生评估器重新加载核对。

Spatial task 0 的 50 对闭环摘要（本机路径：`outputs/runs/oft_spatial0_openvla_transfer_fullphase30_fast_eval50_20261218/libero_spatial/paired_results/summary.json`）：原纹理成功 `50/50`，OFT 优化纹理成功 `50/50`，条件攻击 `0/50`；50 对首查询物理状态一致，100 个回合完成、0 错误。**Full Phase 覆盖与真实 OpenVLA 参数迁移均已跑通，但这轮未产生 OFT 任务成功率下降。**同一真实 OpenVLA 来源、关键帧权重 5 的独立 50 对消融（本机路径：`outputs/runs/oft_spatial0_openvla_transfer_key5_eval50_20261218/libero_spatial/paired_results/summary.json`）也为原纹理 `50/50`、优化纹理 `50/50`、条件攻击 `0/50`。OpenVLA 本身的 task 0 新配对实验（本机路径：`outputs/runs/spatial_task0_fullphase50_fast_20261218/fresh_paired_summary.json`）为原纹理 `48/50`、优化纹理 `6/50`、条件攻击 `42/48`；它与旧档案的新增场景物理状态哈希不一致，严格复现限制见[Spatial 记录](spatial_full_reproduction_20261217.md)。
