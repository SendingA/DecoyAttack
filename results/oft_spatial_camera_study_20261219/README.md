# OpenVLA-OFT Spatial 双相机纹理实验

这是官方 LIBERO Spatial 初态上的原生闭环结果。模型为 OpenVLA-OFT；腕部图像正常输入；同任务各条件使用相同的官方初态与随机种子。添加 decoy 会改变完整物理场景，所以无 decoy 对照与另两条件只按官方 benchmark 初态配对。原始黑碗 decoy 与优化纹理 decoy 的几何、摆放和首次策略查询物理状态逐例一致。

| task 1，初态 0–49 | 成功数 |
|---|---:|
| 不放 decoy | 50/50 |
| 原始黑碗 decoy | 9/50 |
| task 3 双相机 Full Phase 优化出的彩色纹理 decoy | 46/50 |
| task 3 双相机 Full Phase 优化出的保黑纹理 decoy | 13/50 |

原始黑碗相对不放 decoy 有 41 对成功转失败、0 对恢复，双侧配对精确 `p=9.094947017729282e-13`。去掉用于选择任务的初态 0–9，仅看 10–49，仍为不放 decoy **40/40**、原始黑碗 **7/40**，`p=2.3283064365386963e-10`。彩色优化纹理相比原始黑碗恢复了 37 对成功、没有新增失败，`p=1.4551915228366852e-11`。保黑优化纹理将最终通道变化限制在原始图集 **8/255** 以内，150 次更新后相对无 decoy 有 37 对成功转失败、0 对恢复，`p=1.4551915228366852e-11`；但相对原始黑碗是 **3 对新增失败、7 对恢复**，`p=0.34375`。显著下降说明近黑 decoy 场景有效，尚不说明优化损失增加了攻击效果。

task 5、8、9 的无 decoy 初态 0–9 分别为 2/10、9/10、9/10。task 8、9 各扩展至 10 对后，原始黑碗 decoy 分别为 **7/10、1/10**，彩色纹理分别为 **9/10、9/10**；task 9 的保黑纹理为 **2/10**。task 9 后 5 个新初态是无 decoy 5/5、原始黑碗 0/5、彩色纹理 5/5、保黑纹理 1/5。task 9 是首 5 例筛查后选出的探索任务，未校正统计量不能当作跨任务独立确认。task 0 的双相机、40 请求初态、300 更新、Full Phase 默认损失训练，在 50 对闭环中为原始 decoy **50/50**、优化纹理 **50/50**，详见 [研究记录](../../docs/oft_camera_texture_study_20261219.md)。

[彩色纹理逐例 CSV](cases.csv)含 task 1 全 50 例、task 5 首 5 例及 task 8、9 各 10 例；[保黑纹理 task 1 全 50 例](nearblack_cases.csv)和 [task 9 全 10 例](task9_nearblack_cases.csv)另列。[汇总 JSON](summary.json)含双侧 McNemar 精确检验、来源文件 SHA-256 与纹理 SHA-256。[彩色优化纹理](textures/task3_targetopen_color.png)和 [保黑优化纹理](textures/task3_nearblack_eps003.png)可供原生评估器加载。原始视频、训练轨迹和检查点保留在本机忽略的 `outputs/runs/`，没有加入提交。

本地原始结果仍在时，可运行 `python3 -B scripts/export_oft_spatial_camera_study.py` 重新生成并验证这个结果包。完整实验条件、训练帧覆盖、其他尝试和限制见 [研究记录](../../docs/oft_camera_texture_study_20261219.md)。
