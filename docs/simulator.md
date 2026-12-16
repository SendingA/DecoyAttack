# CPU 场景与初态复核

在项目根目录执行下列命令。脚本会在本地精确 Conda 环境中启动四个独立进程，使用 OSMesa 软件渲染，并禁用 CUDA 设备。临时的 LIBERO 配置和缓存位于 `outputs/validation/` 的独立子目录，运行结束后自动清理。

```bash
python3 -B scripts/check_simulator.py
```

需要减少并发时可用 `--workers 1`。如已在其他位置恢复精确环境，使用 `--prefix` 指定 Conda 环境根目录，支持绝对路径或项目相对路径。每次运行会更新 [simulator.json](../outputs/validation/simulator.json)。`--state-id` 可将每个任务实际重建的场景切换至同一个指定初态，范围为 0–49。

## 本次覆盖

- 四套 LIBERO 的 40 个任务各反序列化 50 个官方初态，并比对 [历史原场景报告](../data/raw/tex3d_runtime/runs/original_scene_four_suites_20261108_01/results.json) 中记录的数组数据类型、形状与内容哈希。2,000/2,000 一致，任务指令也一致。
- 每个任务实际重建初态 0 下的无 decoy 场景。沿用历史随机数重置、环境种子 0 和 10 个稳定动作，再调用原评估模块的 `array_digest` 与 `scene_fingerprint`。模拟器状态哈希、包含模型结构与纹理的完整场景哈希均为 40/40 一致。
- 重新渲染 40 张 256×256 的 agentview 图像，检查非恒色、形状及 uint8 类型。报告保存这些新图像的哈希，未与历史 RGB 像素逐一比较。
- 检查范围截止于第一步策略输入之前。其余每任务 49 个初态只核对反序列化数据。此检查未加载模型权重、执行策略闭环或运行纹理优化。

## 新增 decoy 与纹理加载

```bash
python3 -B scripts/check_decoy_simulator.py
```

该命令接受相同的 `--prefix`、`--workers` 和 `--state-id` 参数。它先独立复核任务内证据，再从每份评估分片取出摆放参数、初态及实际加载的纹理路径。Spatial Task 0 的两个条件分别使用 `task0-clean` 和 `task0`，其余 Spatial 任务使用 `tasks1-9`，其他三个 suite 使用 `current`。场景构建、哈希与纹理模块的来源均按 [引擎清单](../configs/engine/sources.json) 核对。

每个任务分别构建原纹理 decoy 和该任务的 100 步 `full_phase` 场景，Object 使用 B 组。脚本加载归档的原生 uint8 纹理，检查像素哈希后上传到独立的 decoy 纹理槽。两个条件分别稳定 10 步，再比较基准初态、模拟器状态和完整场景哈希。按照原评估定义，完整场景哈希仅排除 decoy 自身的可变纹理区。两个条件各渲染一次，首帧 RGB 是否变化单独记录，不能据此推断任务成功率。

本次 [decoy_simulator.json](../outputs/validation/decoy_simulator.json) 使用初态 0。40/40 对的物理状态与历史记录一致，共渲染 80 张首帧图像。40 对图像在加载对应的归档纹理后均有像素变化。
