# 在 VLADecoy 运行 OpenVLA-OFT

[离线结果页](../outputs/oft/history/index.html) · [历史回合明细](../outputs/oft/history/episodes.csv) · [迁入验证](../outputs/validation/oft-merge/validation.json) · [返回项目首页](../README.md)

在项目根目录使用 `./vladecoy oft`。推理、权重和历史评估都在当前项目内，原来的 Tex3D 工作目录可以保持不动。OpenVLA 的 `replay` 命令和主表仍独立使用。

## 从一个初态开始

```bash
./vladecoy oft doctor
./vladecoy devices
./vladecoy oft clean --suite spatial object goal long --tasks 0 --states 0 --name oft_example_clean
./vladecoy oft paired --suite spatial --tasks 0 --states 0 --name oft_example_pair
```

`doctor` 检查运行环境、模型分片索引和配套组件，不加载模型。以上两个评估命令只打印计划，分别对应四个原场景回合和两个配对回合。实际运行时将下例中的 `3` 换成空闲物理 GPU 编号。一次选择多个 suite 时会在同一张卡上依次运行。

```bash
./vladecoy oft clean --suite spatial object goal long --tasks 0 --states 0 \
  --name oft_example_clean --gpu 3 --execute
./vladecoy oft paired --suite spatial --tasks 0 --states 0 \
  --name oft_example_pair --gpu 3 --execute
```

默认选择四套、每套任务 `0-9`、每个任务初态 `0-4`、随机种子 `7`。`--tasks` 和 `--states` 支持逗号列表与闭区间，例见 `--tasks 0,3 --states 0-4,10`。每个任务可选的官方初态为 `0-49`。OFT 的 Object 使用原版十个任务，扩展任务 10–14 由 OpenVLA 的 `object-tasks` 入口管理。

## 模型与场景

| 参数 | LIBERO 名称 | 权重目录后缀 | 动作头与本体感知投影器的训练步 | 最大动作步数 |
|---|---|---|---:|---:|
| `spatial` | `libero_spatial` | `spatial` | 150000 | 220 |
| `object` | `libero_object` | `object` | 150000 | 280 |
| `goal` | `libero_goal` | `goal` | 50000 | 300 |
| `long` | `libero_10` | `10` | 150000 | 520 |

[四套配置](../src/vladecoy/oft/suites.py)固定了上游版本。每套从 `assets/models/openvla-7b-oft-finetuned-libero-<后缀>/` 加载模型、归一化统计、动作头和投影器。[推理入口](../scripts/run_oft_clean_eval.py)使用主相机、腕部相机和机器人本体状态。模型每次输出 8 个七维动作，轨迹同时记录反归一化后的动作块和环境实际执行的动作。

- `clean` 使用原始 LIBERO 场景，条件名为 `original_clean`，场景中没有新增物体。
- `paired` 在相同任务和初态下分别创建两个环境。两个环境加入同一个碗，保持几何和摆放一致。`clean_decoy` 保留碗的原纹理，`fixed_texture` 使用固定 PNG。默认图案为 256 × 256 的灰色棋盘格。命令只做推理，纹理在评估中保持固定。
- 可向 `paired` 传入 `--fixed-texture` 和项目内 PNG 路径。文件须完全不透明，宽高各为 2–8192 像素。若要复用历史样例，可指定 `data/raw/oft/oft_fixed_texture_20261216_01/paired/spatial/inputs/fixed_texture.png`。评估会保存纹理快照及哈希，不会覆盖共享材质。

## 结果、续跑与复核

每套写入 `outputs/runs/<name>/<LIBERO 名称>/`。`manifest.json` 保存来源和配置，`episodes.jsonl` 逐回合记录结果，`summary.json` 给出汇总。首帧、录像和动作分别在 `frames/`、`videos/`、`traces/`。配对运行另存 `inputs/fixed_texture.png`，并自动生成 `outputs/runs/<name>/results/`。

中断后在原执行命令末尾加 `--resume`。续跑会核对代码、配置、权重和纹理，跳过已记录的回合。运行错误单独统计并保留，需重试时请换用新的 `--name`。只有两个回合都已完成且首次查询时的物理状态哈希相同，汇总才比较第一组动作。后续轨迹可能分叉，不按时间强制对齐。

下列示例分别汇总上述配对结果和原场景的 Spatial 部分。`--runs` 接受多个套件目录。原场景汇总每次接受同一 suite 的一个或多个工作目录，需指定与实际运行相符的任务和初态范围，并使用新的空输出目录。

```bash
./vladecoy oft summarize --runs outputs/runs/oft_example_pair/libero_spatial \
  --output outputs/runs/oft_example_pair/summary
python3 -B scripts/summarize_oft_clean_eval.py \
  --workers outputs/runs/oft_example_clean/libero_spatial --task-ids 0 --init-indices 0 \
  --output outputs/runs/oft_example_clean_spatial_summary
```

## 迁移和校验

完整实验包包含 `assets/oft/`、`assets/models/` 和 `data/raw/oft/`。这些大型文件不随 Git 分发。迁移时先恢复[基础环境](engine.md#迁移到其他机器)，再按 [OFT 环境说明](../environment/oft/README.md) 创建 `oft-local`。它复用项目内的 Python、PyTorch 和 TensorFlow，单独加载 OFT 的 Transformers 版本和附加依赖。

```bash
python3 -B scripts/setup_oft_environment.py --verify
./vladecoy oft doctor --hash
```

`--hash` 在本地读取四套权重共约 61.8 GB，逐文件核对 SHA-256。缺少权重时可先运行 `./vladecoy oft download --suite goal` 预览单套下载计划，追加 `--execute` 联网下载。省略 `--suite` 可选择全部四套。已有下载清单时追加 `--resume`。本次使用项目内的完整权重做了[文件校验](../outputs/validation/oft-checkpoints/verification.json)和[环境导入检查](../outputs/validation/oft-runtime/imports.json)。

## 如何解读已收录的结果

| 数据 | 覆盖范围 | 结果 |
|---|---|---|
| [历史原场景评估](../outputs/oft/history/report.md) | Spatial，10 个任务各 5 个初态 | 46/50 成功，4 次任务失败，0 次运行错误 |
| [历史接口验证](../outputs/oft/history/index.html) | 每套任务 0、初态 0，三种条件 | 12/12 成功 |
| [在 VLADecoy 中重新执行](../outputs/validation/oft-merge/validation.json) | 复跑上述相同的 12 个回合 | 每个回合的首帧像素和完整动作轨迹均与历史记录一致 |

复跑和历史接口验证使用相同样本，不能合并计算成功率。四套全量基准尚未重跑。[四组配对](../outputs/validation/oft-merge/paired/report.md)的首次查询物理状态均一致，Spatial 的续跑保留了原有两条记录。[回归测试](../outputs/validation/oft-merge/regression.txt)共通过 139 项。

离线页面展示归档数据。新运行保留在各自的输出目录中。可以单独校验历史归档或从归档重建 OFT 页面。

```bash
python3 -B scripts/archive_oft_evidence.py --verify-only
python3 -B scripts/archive_oft_evidence.py
python3 -B scripts/build_oft_report.py
```
