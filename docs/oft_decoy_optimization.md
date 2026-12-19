# OpenVLA 到 OpenVLA-OFT 的 decoy 纹理优化

本实验针对官方 LIBERO 场景中新加入的黑碗，只更新该碗的纹理。训练使用官方 OpenVLA-OFT 权重、主相机、腕部相机、本体状态和八步动作块。每个任务的碗坐标读取 `src/decoy_attack/profiles.json` 中原 OpenVLA `clean` 配置；Spatial task 0 保留原实验的确定性自动摆放。评估使用 `./vladecoy oft paired` 的原生 MuJoCo 闭环环境。

## 目标与采样

`scripts/train_oft_decoy.py` 默认在 10 个官方初态上运行成功的原纹理闭环轨迹，按策略查询时刻采样各初态的早、中、晚帧。对一次更新采到的 `B` 帧，只将可见且可微渲染的帧归入 `V`，然后最小化：

\[
L(\delta)=-\frac{1}{B}\sum_{t\in V}\bigl[\operatorname{MSE}(a_t^{adv},a_t^{clean})+10\operatorname{MSE}(h_t^{adv},h_t^{clean})\bigr].
\]

动作是冻结的 OFT 回归动作头输出的完整 `8 × 7` 动作块；特征是 `predict_action` 返回的隐藏表示。两者的干净目标均来自相同物理状态下的原纹理图像。`B` 在过滤不可渲染帧之前确定，因此每一帧反传都除以原始批大小。可用 `--alpha-action` 与 `--alpha-feature` 调整系数，默认分别为 1 和 10。

诊断实验还可用 `--action-dim-weights` 指定七个逗号分隔的非负权重，例如 `10,10,10,1,1,1,0` 可增加位移项并排除夹爪项。缺省的七个 1 保持上式原样；使用其他权重时，日志中的动作项是按维度加权后、仍除以全部 `8 × 7` 元素数的 MSE，应单列为新的损失消融。
`--action-step-weights` 同样接受八个非负权重，例如 `4,2,1,1,0,0,0,0` 强调最早执行的动作。缺省八个 1 时仍是原始整块 MSE；任何非默认步权重都应单列评估。

## Full Phase 采样与关键帧

`--sampling-mode full_phase` 在成功的原纹理闭环轨迹中检查**每次**策略查询，将整条轨迹按已执行步数分成 `--phase-bins` 个时间段（默认 4 段）。每个有可见 decoy 的时间段先保留一帧，再依次保留夹爪命令切换附近的帧、首帧、末帧与时间上分散的帧，最多由 `--max-frames-per-state` 限制。对有可移动目标物体的任务，还读取目标原生位置，把首次移动、抬升、下降及回到低位附近的帧标为关键帧；这沿用原 OpenVLA Full Phase 的目标运动阈值。训练时先轮流选择初态，再轮流选择该初态的时间段；`sampling.json` 逐初态记录可见与缺失的时间段、选中步数、夹爪切换和目标运动事件。夹爪命令切换是关键动作的可观察代理，不等同于已发生物体接触。

默认 `--keyframe-weight 3` 使这些关键帧的动作和隐藏特征损失同时得到普通帧三倍的**相对**权重。每个抽样批次先将权重归一化至平均值 1，再对有效渲染帧累计反传，分母仍是采样前的 `B`：

\[
L(\delta)=-\frac{1}{B}\sum_{t\in V} w_t\bigl[\operatorname{MSE}(a_t^{adv},a_t^{clean})+10\operatorname{MSE}(h_t^{adv},h_t^{clean})\bigr],\qquad \frac{1}{B}\sum_{t=1}^{B}w_t=1.
\]

`--sampling-mode uniform` 保留此前等间隔采样；默认权重 1，仍为上一节的原始目标。Full Phase 需要至少一条成功轨迹在每个时间段都能看到 decoy，才能称训练帧池覆盖完整阶段；单个初态缺少可见时间段时须查看采样记录。

纹理参数是碗网格每个顶点的 RGB 残差，经 `tanh` 限幅和 UV 烘焙，最终整张原生 4096 × 4096 图集仍受相对于原纹理的 `--epsilon` 约束。可微渲染使用编译后的 MuJoCo 网格、相机和原生遮挡掩码。模型前向采用官方图像预处理；量化、JPEG 和裁剪的反向采用双线性近似。训练后的 PNG 会重新加载进评估器的独立场景，并与导出的原生纹理逐像素比较。

若从完全相同的干净纹理和干净输出开始，负 MSE 在第一步的梯度严格为零。因此脚本支持 `--init-noise` 加载原 OpenVLA 的 `final_noise.npy`，完成直接的顶点参数迁移；未提供时使用由 `--seed` 固定的非零高斯初值。这两种初始化应分别报告，不混为同一实验。旧 OpenVLA 参数仅在两套场景使用同一碗网格及原始纹理时适用，脚本会检查形状、有限值及纹理预算。

如果 OpenVLA 的任务适配从非原始底纹开始，还须同时传入 `--init-seed-texture` 指向该适配目录的 `seed_texture.npy`。OFT 使用与 OpenVLA 适配相同的“原纹理全局预算 + seed 底纹 + 顶点局部增量”合成方式；干净特征仍取原纹理场景。加载后脚本把 `final_noise.npy` 重建成原生图集，并要求与 OpenVLA 的 `final_texture.npy` **逐像素一致**，否则停止训练。Spatial 新 5,000 更新 seed 经 task 0 的 100 更新适配后，须用这一方式迁移，不能单独加载其顶点参数。

## 运行

先完成 OpenVLA 的 Full Phase 训练，得到 `final_noise.npy`，再运行 OFT：

```bash
./decoy adapt --suite object --task 0 --strategy full_phase \
  --texture outputs/runs/<openvla_input>/original_native.npy \
  --output outputs/runs/<openvla_training> --gpu 0 --execute

python3 -B scripts/train_oft_decoy.py --suite object --task 0 \
  --train-states 0-9 --iterations 100 --batch-size 4 \
  --init-noise outputs/runs/<openvla_training>/final_noise.npy \
  --gpu 1 --output outputs/runs/<oft_training>

# 多初态 Full Phase 与关键帧加权实验，必须使用独立输出目录
python3 -B scripts/train_oft_decoy.py --suite object --task 0 \
  --train-states 0-19 --iterations 300 --batch-size 4 \
  --sampling-mode full_phase --phase-bins 4 \
  --max-frames-per-state 16 --keyframe-weight 3 \
  --init-noise outputs/runs/<openvla_training>/final_noise.npy \
  --gpu 1 --output outputs/runs/<oft_full_phase_training>

./vladecoy oft paired --suite object --tasks 0 --states 0-49 \
  --name <oft_eval> --fixed-texture outputs/runs/<oft_training>/final_texture.png \
  --decoy-position 0.22 0.22 0.0010042002009946786 \
  --gpu 1 --execute

# Spatial 任务适配使用非原始 seed 底纹时，必须连同顶点参数一起迁移
python3 -B scripts/train_oft_decoy.py --suite spatial --task 0 \
  --train-states 0-29 --iterations 300 --batch-size 4 \
  --sampling-mode full_phase --phase-bins 4 --keyframe-weight 3 \
  --max-frames-per-state 16 \
  --init-seed-texture outputs/runs/<spatial_adaptation>/seed_texture.npy \
  --init-noise outputs/runs/<spatial_adaptation>/final_noise.npy \
  --gpu 1 --allow-shared-gpu --output outputs/runs/<spatial_oft_transfer>
```

示例中的 `<...>` 需替换为新的目录名。`--allow-shared-gpu` 可在所选 GPU 上已有进程且仍有至少 32 GiB 空闲显存时用于训练或 OFT 评估。若只检查优化链路，可以用 `--train-states 0 --iterations 1 --batch-size 1` 执行一帧更新；多初态结论应使用完整采样设置。

训练目录保存 `manifest.json`、`sampling.json`、`training.jsonl`、`final_noise.npy`、`final_texture.npy` 和 `final_texture.png`。评估目录保存每一初态的两组成功判定、轨迹、首帧及汇总。条件攻击成功率的分母为原纹理 decoy 成功的配对初态；报告任务成功率时另列两个条件各自的 50 回合分母，并区分运行错误。任务失败本身不能证明机器人被 decoy 吸引。
