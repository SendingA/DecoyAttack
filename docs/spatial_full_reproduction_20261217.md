# Spatial Suite 从零复现记录 · 2026-12-17

已完成的 task 0 三组 50 初态闭环实验见[仓库内精简结果](../results/spatial_task0_oft_transfer_20261218/README.md)。下文的 `outputs/runs/` 是本机完整记录路径，不随 Git 提交；Spatial 10 任务全套实验尚未完成。

## 2026-12-18 加速优先路径

用户希望先拿到可解释的结果，不等待 2,950 个全量回合。已暂停六条件 315 阶段队列，保留其 `completed.json` 的两个完整分片及当前未验收分片原始文件；旧监督器状态（本机路径：`outputs/runs/spatial_all_supervisor_20261218/status.json`）标记为暂停。新task 0 Full Phase 优先队列（本机路径：`outputs/runs/spatial_task0_fast_supervisor_20261218/status.json`）先执行同协议的 100 次纹理适配，再在 50 个官方初态分别跑原纹理和优化纹理，共 **11 阶段、100 原生闭环回合**。只调整执行顺序和任务范围，不改变 100 次训练、纹理位置、损失或评估初态。旧 task 0 记录为原纹理 `50/50`、Full Phase `7/50`、条件攻击 `43/50`；新实验已独立验证，结果见下文。本次结果目录为 `outputs/runs/spatial_task0_fullphase50_fast_20261218/`。

OFT 热启动优先队列（本机路径：`outputs/runs/spatial_oft_transfer_fast_supervisor_20261218/status.json`）已在 task 0 适配验证通过后于 GPU 1 完成训练和 50 对闭环评估，无需等待原 OpenVLA 队列的 100 个评估回合。它使用 30 个训练初态、四段 Full Phase、关键帧权重 3 和默认 1:10 损失。六条件队列的数据已保留，若以后继续，需先处理其未验收的中断分片，再用原计划续跑。

task 0 的 100 更新适配及两个条件各 50 个回合均已完成，11 个阶段全部通过各自验证。本次新回合的完整配对摘要（本机路径：`outputs/runs/spatial_task0_fullphase50_fast_20261218/fresh_paired_summary.json`）：原纹理成功 **`48/50`**、Full Phase 优化纹理成功 **`6/50`**；42 对原纹理成功而攻击失败、0 对恢复、2 对都失败，条件攻击 **`42/48`（87.5%）**。100 个回合完成、0 运行错误；50 对的官方初态、扩展场景初态和完整物理状态哈希均分别一致。与旧 task 0 的 `50/50`、`7/50`、`43/50` 条件攻击相比，效果量级接近。

严格历史复现的汇总仍被原始校验器拒绝：本次两条件的官方 benchmark 初态哈希各 `50/50` 与旧记录一致，但新增 decoy 后的场景初态和完整物理状态哈希各 `0/50` 一致。旧档案的逐回合场景元数据未保留，不能确定漂移来自具体哪项物理状态；**因此这些是完整的新配对实验结果，不是逐物理状态复刻旧实验的证明**。独立汇总（本机路径：`outputs/runs/spatial_task0_fullphase50_fast_20261218/fresh_paired_summary.json`）保留两种哈希比较与各阶段验收哈希。最后分片曾在 worker 获取 GPU 前遇到别的进程占用，失败尝试日志已归档（本机路径：`outputs/runs/spatial_task0_fullphase50_fast_20261218/failed_admission_attempts/recovery.json`），未包含评估回合，之后只重跑该分片。原严格汇总器状态（本机路径：`outputs/runs/spatial_task0_fast_supervisor_20261218/status.json`）保留历史哈希拒绝原因。

真正的 Spatial OpenVLA→OFT 热启动训练（本机路径：`outputs/runs/oft_spatial0_openvla_transfer_fullphase30_fast_20261218/manifest.json`）已完成：从本次 task 0 适配的底纹与顶点参数逐像素重建原生纹理，30 个成功训练初态提供 297 帧，四段均覆盖，141 个关键帧，默认 1:10 损失、关键帧权重 3、300 次更新。50 对原生闭环（本机路径：`outputs/runs/oft_spatial0_openvla_transfer_fullphase30_fast_eval50_20261218/libero_spatial/paired_results/summary.json`）为原纹理 `50/50`、OFT 优化纹理 `50/50`、条件攻击 `0/50`，100 个回合无错误。迁移链路有效，但这张纹理尚未降低 OFT task 0 成功率。

为进一步检验关键帧强度，另从**同一 OpenVLA task 0 来源参数**开始，将相对权重从 3 改为 5，保持默认动作/隐藏特征系数 `1:10`、30 初态和 300 更新；独立训练清单（本机路径：`outputs/runs/oft_spatial0_openvla_transfer_key5_20261218/manifest.json`）验证四段覆盖、来源纹理逐像素一致及原生重新加载。另一次 50 对原生闭环（本机路径：`outputs/runs/oft_spatial0_openvla_transfer_key5_eval50_20261218/libero_spatial/paired_results/summary.json`）仍为原纹理 `50/50`、优化纹理 `50/50`、条件攻击 `0/50`，100 个回合无错误。提高真实迁移的关键帧权重到 5 也未降低 OFT task 0 成功率。

目标是 README 的 Spatial 全部六个条件：先用原场景目标碗训练 5,000 次更新的 Spatial seed，再对 10 个任务分别执行 Full Phase 100 更新与 Refresh 100 更新，并对每个任务的 50 个官方初态评估无 decoy、原纹理 decoy、仅 seed、Full Phase、Refresh 和 Universal。计划含 20 个适配阶段、295 个原生评估分片、2,950 个独立闭环回合以及 3,000 条条件记录；task 0 的 Universal 与 Full Phase 复用同一回合。历史成功数依次为 `395/500`、`367/500`、`363/500`、`16/500`、`25/500` 和 `13/500`；Full Phase 条件攻击为 `353/367`（96.2%）。本次纹理、日志和回合均须重新生成；历史 `data/raw/` 未随 Git 发布。

## 执行记录与证据

- Spatial seed 主进度（本机路径：`outputs/runs/spatial_full_seed_graphics_20261217/status.json`）保存预检、两步 smoke、5,000 更新正式训练及原生评估。外层启动器在正式子进程运行期间停止，子进程独立完成所有 5,000 更新和三个 50 初态评估；恢复记录（本机路径：`outputs/runs/spatial_full_seed_graphics_20261217/host_recovery.json`）核验了冻结环境、源码、协议和子进程的完整状态后，才导出新 seed 验证（本机路径：`outputs/runs/spatial_full_seed_graphics_20261217/validation.json`）。旧 Docker 参考指标文件缺失，故指标对比（本机路径：`outputs/runs/spatial_full_seed_graphics_20261217/comparison.json`）明确记为不可用。本机适配记录（本机路径：`outputs/runs/spatial_full_seed_graphics_20261217.host_override.json`）记录额外的 GPU 准入和编译架构设置。
- 预检和 smoke 均已完成；本次正式 seed 流水线先测得 Spatial task 0 原场景 `48/50` 成功。仓库旧记录的该单项为 `46/50`，因此新回合已经出现差异；后续须以新队列的配对指标和 `comparison.json` 为准，不能直接沿用旧成功率。
- 本次 seed 的正式结果（本机路径：`outputs/runs/spatial_full_seed_graphics_20261217/formal/results.json`）：原场景成功 `48/50`；作者合成渲染攻击成功 `26/50`，条件攻击 `23/48`；原生重新加载纹理攻击成功 `48/50`，条件攻击仅 `2/48`。合成与原生效果差距明显。这是对原场景物体训练的 seed 验证，**不是新增 decoy 的六条件任务表**，后者仍待独立队列完成。
- 六条件队列记录（本机路径：`outputs/runs/spatial_all_supervisor_20261218/status.json`）保存原计划和暂停前已完成的两个分片；其原结果目录为 `outputs/runs/spatial_all_graphicsseed_repro_20261217/`。该 task 0 的 100 回合实验现已完成。
- 计划使用仓库冻结的数值源码和历史场景 profile。原版 GPU 1 准入把桌面图形显存也计为占用；新[宿主启动器](../scripts/run_spatial_seed_graphics_gpu1.py)仅在 GPU 1 无计算进程、使用显存低于 4 GiB 且利用率低于 10% 时放行，并把 A6000 的 CUDA 编译目标设为 8.6。冻结训练代码和 5,000 更新协议未改动。单独的[队列接续脚本](../scripts/continue_spatial_full_reproduction.py)只在种子验证通过、GPU 0 空闲后启动后续任务。

全条件队列的 20 个适配阶段总计 2,000 次更新，加上 seed 共 7,000 次更新。历史对比按同一官方初态、场景和完整初始物理状态哈希执行；新训练可能产生与历史不同的成功率与步数，届时 `comparison.json` 会明确列出差异，不能预先把历史 96.2% 当成本次结果。

OpenVLA-OFT 的独立 Spatial task 0 Full Phase 采样训练和 50 对闭环评估已完成，结果见[本机复现记录](reproduction_20261217.md#4-oft-spatial-task-0-的-full-phase-实测)。该 OFT 实验从随机顶点参数开始，不与当时尚在训练的 OpenVLA seed 混合统计。

真正从本次 OpenVLA Spatial task 0 适配纹理热启动的 OFT 实验已由上方优先迁移监督器（本机路径：`outputs/runs/spatial_oft_transfer_fast_supervisor_20261218/status.json`）完成。它读取 task 0 适配阶段的 `seed_texture.npy` 与 `final_noise.npy`，在 OFT 训练前逐像素核对重建的 OpenVLA 原生纹理；训练和闭环结果见本页开头的加速优先路径。

在本次 Spatial 来源纹理生成前，曾使用已验证的 **Object 来源** OpenVLA seed 底纹和顶点参数，在 Spatial OFT task 0 做了一初态、一次更新的迁移路径预检（本机路径：`outputs/runs/oft_spatial0_seededtransfer_objectsource_smoke_20261217/manifest.json`）：训练前重建纹理与 OpenVLA 原生 `final_texture.npy` 逐像素一致，四段均有可见帧，更新有有效梯度，导出的 PNG 经独立评估器原生重新加载后逐像素一致。该预检只证明代码链路，不能作为 Spatial 来源纹理的迁移成绩。

## 手动检查

```bash
cat outputs/runs/spatial_full_seed_graphics_20261217/status.json
cat outputs/runs/spatial_task0_fast_supervisor_20261218/status.json
cat outputs/runs/spatial_task0_fullphase50_fast_20261218/completed.json
cat outputs/runs/spatial_oft_transfer_fast_supervisor_20261218/status.json
```

优先队列全部分片已完成；查看 `outputs/runs/spatial_task0_fullphase50_fast_20261218/fresh_paired_summary.json` 的两条件成功率、条件攻击率和新旧哈希比较。严格历史比较没有通过，因此 `metrics.csv` 与 `comparison.json` 未由原比较器生成。原六条件队列未完成，不能以 task 0 的结果推算全套 10 个任务。
