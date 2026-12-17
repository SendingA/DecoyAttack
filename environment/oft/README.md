# OpenVLA-OFT 本地运行环境

OFT 位于 `environment/conda_envs/oft-local`，使用项目内
`environment/conda_envs/openvla-local` 的 Python 3.10、PyTorch 和 TensorFlow。
专用的 Transformers 源码和七个附加 Python 包在 OFT 环境中优先加载。
不用激活 Conda，也不用原来的 Tex3D 工作目录。

在 VLADecoy 根目录验证现有环境。校验包括三份上游源文件和资源的 SHA-256、
七个 wheel 的 SHA-256、实际导入路径、四套 LIBERO 注册信息和动作维度。
该步骤禁用 GPU。结果写入 [imports.json](../../outputs/validation/oft-runtime/imports.json)。

```bash
python3 -B scripts/setup_oft_environment.py --verify
```

迁移完整实验包时保留 `assets/oft/`、`assets/models/` 和基础环境归档，
跳过 `environment/conda_envs/openvla-local` 与 `environment/conda_envs/oft-local`
两个已经解包的目录。移动位置后，环境内的绝对前缀需要重建。
先按[基础环境说明](../../docs/engine.md#迁移到其他机器)恢复 openvla-local，
再用下列命令离线创建并验证 OFT 环境。

```bash
python3 -B scripts/setup_oft_environment.py
```

如果已经恢复基础环境，但缺少 `assets/oft/` 下的源文件包或 wheel 缓存，可以联网恢复。
脚本按 [sources.json](sources.json) 锁定的 Git 提交导出指定路径，
按 [requirements.txt](requirements.txt) 获取并验证 wheel。
若已存在的源码与清单不符，脚本报错并保留现场。

```bash
python3 -B scripts/setup_oft_environment.py --fetch
```

运行环境安装不包含模型权重。模型目录和推理入口见[项目说明](../../README.md)。
原有 OpenVLA 依赖和本次新增的 OFT 依赖分别存放，运行初始镜像中的
`tools/prepare_environment.py` 只恢复前者。
