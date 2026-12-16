# OpenVLA 训练与评估引擎

在项目根目录用系统 Python 3.10 或更高版本发起调度。下列 `./decoy` 训练和评估命令默认只打印计划，路径以项目根目录为基准。执行单个作业需要显式追加 `--gpu N --execute`，其中 N 是空闲的物理卡编号。父进程和工作进程都核验设备。输出必须是 `outputs/runs/` 下未使用的子目录。已有目录保留，程序不会接管或覆盖。

## 先核验输入

```bash
./decoy doctor
./decoy profiles
python3 -B tools/prepare_environment.py --verify
python3 -B tools/audit_imports.py
PYTHONPATH=src python3 -B -m unittest discover -s tests/engine -v
```

`doctor` 检查入口、CUDA 编译器、OSMesa、LIBERO、四个模型索引和 16 个权重分片是否存在。它不会逐字节核验模型。原始模型摘要保存在 `environment/model_sha256.json`。环境验证核对 183 个 Python 包、pip 依赖关系和 1,342 个冻结文件，结果见 `outputs/engine/environment_validation.json`。导入检查在禁用 CUDA 的独立子进程中加载四个历史快照，检查实际的 Python 包、搜索路径和工作区动态库位置，结果见 `outputs/engine/import_validation.json`。

`src/decoy_attack/profiles.json` 保存 223 个历史命令的公共参数、逐任务差异、来源和 SHA-256。来源基准目录是 `data/raw/`。每次规划都会检查静态参数，单测另外与历史命令逐项核对初态 ID、试验次数和非路径参数。需要审计配置提取时，可用以下命令生成一份新的文件并比较。

```bash
python3 -B tools/freeze_profiles.py --output outputs/engine/rebuilt.json
cmp src/decoy_attack/profiles.json outputs/engine/rebuilt.json
```

## 复用纹理进行评估

```bash
./decoy evaluate --suite spatial --task 0 --state-ids 0-49 --original-scene \
  --output outputs/runs/spatial0_without
./decoy evaluate --suite spatial --task 0 --state-ids 0-49 \
  --output outputs/runs/spatial0_clean
./decoy evaluate --suite spatial --task 0 --state-ids 0-49 \
  --texture data/raw/tex3d_runtime/runs/added_decoy_adaptation_full_phase_20261019_03/train/final_texture.npy \
  --output outputs/runs/spatial0_full
./decoy evaluate --suite spatial --task 2 --state-ids 10-49 --spatial-version current \
  --texture data/raw/tex3d_runtime/runs/spatial_seed_only_all10_20261021_01/inputs/seed_texture.npy \
  --output outputs/runs/spatial2_seed_only
```

- `--original-scene` 使用历史 `original_scene_baseline_worker.py`。该控制条件禁止注入物体或载入纹理，并记录每回合模型结构及纹理前后哈希。无上述选项且未指定纹理时使用新增黑碗原始纹理。
- `--texture` 读取原生 HWC uint8 的 NPY。评估执行零步更新。默认初态为 0–49，0–9 是训练面板，10–49 是留出面板。单个条件的任务失败率不能直接解释为配对 ASR。
- `configs/engine/sources.json` 按版本列出每个数值文件的相对路径与哈希。共同实现位于 `vendor/tex3d/openvla/`，早期不同文件位于 `vendor/spatial/`。启动时只物化所选版本记录的源码，不会把新模块混进旧快照。
- Spatial 任务内实验默认自动选择 Task 0 clean、Task 0 训练与纹理评估、Tasks 1–9 三组历史源码。Task 0 保留自动摆放，其余任务保留坐标。Spatial 仅用 seed 和跨任务迁移评估指定 `--spatial-version current`。若源任务直接引用其原任务内结果，则该源任务使用原任务内版本。其他 suite 与四套原场景均使用后续统一实现。
- 正式结论应另行核对任务、纹理、物理初态、完整回合及有效分母。阶段完成时检查 `launcher_status.json`、`validation.json` 与 `summary.json`。原场景另有 `original_scene_proof.json`。

## 训练流程

以下示例依次规划同一套实验的不同阶段。实际执行需先完成每个上游作业。Object、Goal、Long 都使用 suite 内 Task 0 的原始黑碗作为静态 seed 起点，然后每个任务独立从选定纹理出发。

```bash
./decoy seed --suite long --task 0 --output outputs/runs/long_seed
./decoy adapt --suite long --task 9 --strategy full_phase --updates 1000 \
  --texture data/raw/DecoyAttack/runs/long_native_seed_all10_20261024_01/jobs/task0_seed_5000/attempt_001/canonical_seed/derived_seed.npy \
  --output outputs/runs/long9_1000
./decoy adapt --suite object --task 1 --strategy refresh \
  --texture data/raw/tex3d_runtime/runs/object_seed_ablation_tasks0_6_20261021_01/jobs/b_seed_5000/attempt_001/final_texture.npy \
  --output outputs/runs/object1_refresh
```

适应训练默认 100 步。refresh 在第 50 步后重新采样。Long 的 1,000 步 full_phase 使用单独的历史配置。Object 的 A、B、C 依次传入 Spatial seed、Object seed、原生 T0。每个训练阶段输出 `final_texture.npy`，不按测试集结果选择更新步。

Goal 和 Long 的 5,000 步 seed 完成后还需离线投影。以下命令在已有原始训练目录中创建新的派生子目录，保留原始数据，仅应用逐通道整数边界。后续训练使用 `canonical_seed/derived_seed.npy`。

```bash
environment/conda_envs/tex3d-docker-v6/bin/python -B tools/canonicalize_native_seed.py \
  --stage outputs/runs/long_seed --original assets/original_texture.png \
  --output outputs/runs/long_seed/canonical_seed
```

Spatial 的原始 5,000 步训练走单独的旧流程。该流程在原场景目标碗上训练，顶点预算为 128/255，历史协议固定物理 GPU 1。只需为下列命令追加 `--execute` 即会依次进行预检、两步 smoke、正式训练和评估。完成后自动把原生评估 PNG 无翻转导出为 `final_texture.npy`。

```bash
./decoy legacy-spatial-seed --output outputs/runs/spatial_seed
```

原始 Docker 负载位于 `assets/conda_docker_exact_v1/project/`。仅宿主启动器为每次运行生成独立 LIBERO 路径。旧训练的顶点噪声不能直接作为新渲染器的输入。CPU 验证重新导出了 Spatial 的原生 PNG，重新执行了 Goal 和 Long 端点投影。三张纹理与归档 NPY 文件逐字节一致。Goal 修正一个颜色通道，Long 无改动。证据分别位于 `outputs/engine/legacy_export/`、`outputs/engine/goal_projection/`、`outputs/engine/long_projection/`。这些验证不涉及重新训练。

## 迁移到其他机器

四套模型、CUDA 12.1 工具链和 conda-pack 归档已在项目内保存为独立副本。运行下列命令按 SHA-256 检查这些副本。模型和归档使用历史摘要，CUDA 清单根据历史文件清单和源目录内容生成。CUDA 保留源包的 101 条内部链接，其中三条 libgfortran 链接在源环境中就没有目标。核验结果记录这些路径，当前 C++ 与 CUDA 编译器可正常启动。

```bash
python3 -B tools/verify_assets.py
```

已解包的 Python 3.10.10 环境位于本项目 `environment/conda_envs/openvla-local/`，兼容入口 `environment/conda_envs/tex3d-docker-v6` 是指向它的内部相对链接。二进制文件含解包时的绝对路径，移动到新位置时要从项目内的归档重新解包。以下命令跳过已解包环境，保留内部链接。目标路径必须未被占用。

```bash
set -e
dest=../VLADecoy-portable
mkdir "$dest"
rsync -a --exclude='/environment/conda_envs/openvla-local' ./ "$dest/"
cd "$dest"
python3 -B tools/prepare_environment.py --prefix environment/conda_envs/openvla-local
python3 -B tools/prepare_environment.py --verify
python3 -B tools/audit_imports.py
./decoy doctor
```

恢复工具在解压前检查 `assets/conda_docker_exact_v1/export/environment.tar.gz` 的 SHA-256，随后执行 conda-unpack，重定位三处可编辑依赖并核验版本。若需在本机另建一套环境，用 `--prefix environment/conda_envs/restored` 指定新目录，然后为单作业命令追加 `--python environment/conda_envs/restored/bin/python`。需自行提供兼容的宿主驱动、Linux 和 NVIDIA 硬件。不能仅凭软件版本相同推断不同硬件上的每次更新或每个回合都逐位一致。
