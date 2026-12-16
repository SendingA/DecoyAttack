# CPU 上的 OpenVLA 首步核验

本检查针对 Spatial、Object、Goal 和 Long 各自的 OpenVLA 7B 权重。每套只运行原场景的 Task 0、初态 0，输入该任务的真实指令和重新渲染的 agentview 首帧。四套的三项初态哈希均与历史摘要相同，首帧解码像素及首条 7 维动作均与历史记录一致，最大动作绝对误差为 0。

该结果验证了模型加载、图像预处理、动作生成和反归一化。没有把动作送回仿真环境继续运行，不覆盖新增 decoy、持续控制、训练、整套成功率或 ASR 的模型端复验。单步一致也无法证明不同计算精度下的整条轨迹一致。

## 在项目根目录执行

```bash
export CUDA_VISIBLE_DEVICES=''
environment/conda_envs/openvla-local/bin/python -B scripts/check_policy_cpu.py \
    --extract-reference outputs/validation/policy_reference
python3 -B scripts/check_policy_cpu.py --precision fp32 --workers 2
python3 -B scripts/check_policy_cpu.py --compare-only
```

第一条 Python 命令用项目内的 PNG 和 NPZ 副本验证参考值。第二条由轻量主进程调度项目内的精确环境，默认每个进程使用 10 个 PyTorch 线程，最多两个模型并行。内存受限时可以改为 `--workers 1`。第三条只比较保存的结果，缺失、维度不符或不一致时返回非零退出码。使用 `--state-id` 可以诊断其他初态，但保存的对照只覆盖状态 0。

## 输入、计算和证据

- 模型权重取自 `assets/models/`，仿真使用 OSMesa，模型和处理器只读本地文件。进程不暴露 CUDA 设备，并在加载模型前确认 PyTorch 的设备为 CPU。
- `scripts/check_simulator.py` 提供隔离环境。仿真载入官方初态，静置 10 步，验证 benchmark 状态、物理状态及完整场景哈希。256×256 原生 RGB 按历史路径旋转 180°，经过 JPEG 编解码、Lanczos3 重采样和 PIL 224×224 缩放。官方处理器使用中心裁剪。
- 通过 `vendor/tex3d/openvla/experiments/robot/openvla_utils.py` 的 `get_vla`、`get_processor` 和 `get_vla_action` 使用 eager attention 进行确定性生成。EPYC 7763 没有原生 BF16 指令，最初的 BF16 执行过慢，已中止。完成的运行将加载的 BF16 参数转换为 FP32，并在视觉骨干入口把处理器的 BF16 图像张量转换为 FP32。只在这个诊断脚本内转换，正式模型代码保持原样。支持原生 BF16 的 CPU 可选 `--precision bf16`，此模式未在本机完成验证。
- 历史对照取自 `tex3d_runtime/runs/original_scene_four_suites_20261108_01` 下对应的 `jobs/<suite>_task_00_eval_00/attempt_001/episodes/state_00/`。其中的 `first_native.png` 与 `trajectory.npz` 已复制到 `outputs/validation/policy_reference/` 内同名子目录。运行无需原项目。对照动作取自 `actions[0]`，为送入夹爪动作后处理前的 7 维数值。
- `outputs/validation/policy_reference.json` 保留历史来源、原文件 SHA-256、解码像素哈希和首动作。`outputs/validation/policy_cpu.json` 记录各套的模型、输入、场景、运行精度和输出。`outputs/validation/policy_comparison.json` 保存逐套一致性和最大绝对差。历史首帧文件及模型推理过程可独立检查。
