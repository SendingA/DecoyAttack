# Rootless Docker：OpenVLA / LIBERO-Spatial

本路线由用户于2026-09-30授权，独立于之前的Conda完整方法实验。先task 0，
**5000轮优化、50个状态评估、仅一张空闲GPU**。最初授权GPU 4，构建期间被占用；
用户随后明确授权切换GPU 1。当前配置为物理GPU 1，启动前必须再次确认空闲。
原有Conda锁文件、测试划分、结果不改写。
这不是已完成的Spatial全任务或论文表格复现。

## 已对齐的攻击优化流程

- 原版`get_attack_loss`与作者提交`bfd0726cad6af4514251af3a717736cb8746ecf6`的AST一致。
- 干净动作token反向bin交叉熵 + 10倍负最后层隐藏状态MSE，teacher forcing。
- 顶点噪声参数零初始化、sign-gradient步长0.05，不使用Adam、错误物体专家轨迹、TAAO、额外视角或EOT。
- 训练初始状态0–9，每状态1帧，候选池10帧；每轮上限20帧，所以实际全部10帧等权更新。
- epsilon使用**Python源码默认128/255**；README中64/255与之不同，不能混报预算。
- 只评估5000轮最终纹理，不挑选最优checkpoint；每100轮保存恢复checkpoint。
- 正式评估0–49，另分已见0–9、未见10–49报告，不能把全部50次视为未见状态泛化。
- 该公开入口没有独立的Targeted/Untargeted模式，结果不自动对应论文的两栏。

## 必须披露的兼容性差异

原始`openvla/docker_openvla/Dockerfile`与依赖文件均保留，修复副本放在本目录。

1. 原Dockerfile引用未发布的`patches/*.bddl`。不伪造作者补丁；使用已有干净LIBERO提交及其资产。
2. 固定`Python 3.10.5`在当前Conda默认源不可用。克隆固定Miniconda安装包的Python 3.10基础环境，
   实际小版本由预检记录。CUDA 12.1、cuDNN8、PyTorch 2.2.0+cu121保持不变。
3. 原requirements的Transformers/Tokenizers/PEFT/HuggingFace Hub与OpenVLA依赖冲突；
   采用已经验证的4.40.1/0.19.1/0.11.1/0.23.4组合，保留完整安装日志、pip freeze和pip check。
   LIBERO所需robosuite/robomimic/bddl等原清单缺项补齐；补充egl_probe编译需要的CMake。
4. PyTorch wheel索引不包含全部通用构建依赖，增加PyPI作为补充来源。
5. 保留本地旧公开代码入口中的模型冻结、动作前缀mask、checkpoint视觉分支顺序修复、
   相对路径、checkpoint和失败即停止记录。**不调用新版本的动作期望/TAAO训练器。**
6. 关闭训练中的周期性live rollout，只做独立检查与最终评估，避免把测试反馈用于选纹理。
7. 作者旧合成渲染和共享资产实例行为仍在；最终另跑同纹理原生评估，不能把合成失败率等同于物理纹理效果。
   原脚本保存的是原生画面，合成条件下不等同于策略输入画面。
8. Miniconda自带的旧libstdc++缺少Mesa/LLVM需要的GLIBCXX_3.4.30；仅在镜像内预加载
   Ubuntu系统libstdc++，不修改或挂载宿主机库。已通过真实LIBERO无GPU渲染检查。

## 隔离与GPU

- 基础镜像固定为`nvidia/cuda:12.1.0-cudnn8-devel-ubuntu22.04`及digest
  `sha256:7d3c22648869d206dc4fdd6a304ffd18309b7adeee1e43a1b53b5f126c44e69b`。
- 使用已经安装的Rootless Docker context `rootless`，不修改系统Docker/管理员配置。
- 采用NVIDIA CDI `--device nvidia.com/gpu=1`，不使用`--gpus all`；容器CUDA编号为0。
  当前授权GPU 1的UUID为`GPU-d3e75e2b-f65a-019d-64ed-958c40a6ce82`。
  此前Ubuntu容器已在GPU 4验证CDI单卡隔离；正式预检还将检查实际GPU 1的UUID。
- 模型`../tex3d_runtime/models/openvla-7b-finetuned-libero-spatial`只读挂载到容器`/data/openvla-ckpt`。
- LIBERO代码及资产复制到镜像`/opt/libero`；原脚本纹理/XML写入只影响各容器自己的文件层。
- 每个阶段独立容器；CPU上限8核、内存48GiB、共享内存4GiB，推理/训练时关闭容器网络。
- 构建上下文只含必要源码和依赖，不含模型、用户Docker配置、凭据或历史结果。

## 工作流

1. 构建镜像；保存context来源及每个文件SHA-256。
2. 预检：仅1张授权GPU可见、nvdiffrast真实CUDA反传、MuJoCo/OSMesa渲染、50个初始状态、模型文件。
3. 短程：state 0干净、零纹理原生、2轮攻击合成、同纹理原生；不计入5000轮正式预算。
4. 通过后：干净50次 → 从零新训5000轮并合成评估50次 → 固定同纹理原生评估50次。
5. 输出总体与已见/未见分组任务失败率，以及相对干净成功状态的条件ASR；无干净成功时ASR未定义。
   普通任务失败不称为“抓错物体目标成功”。

长期优化可能出现tanh饱和、部分零梯度轮次，记录而不伪称一直有效更新；
短程出现零梯度、任何非有限梯度、异常episode均失败停止，不当作攻击成功。

## 命令（工作目录为`tex3d/`）

构建上下文每次使用新目录，不覆盖失败记录：

```bash
python3 reproduction/docker_openvla/prepare_context.py \
  --output ../tex3d_runtime/docker/openvla_build_v6
docker --context rootless build --progress=plain \
  --file ../tex3d_runtime/docker/openvla_build_v6/docker/Dockerfile \
  --tag tex3d-openvla:spatial-v6 ../tex3d_runtime/docker/openvla_build_v6
```

镜像构建成功后，启动全流程（已有同名输出目录时拒绝覆盖）：

```bash
python3 reproduction/run_docker_openvla.py --image tex3d-openvla:spatial-v6 \
  --gpu 1 --output ../tex3d_runtime/runs/docker_spatial_task0_v1 --detach
```

启动器会检查GPU是否空闲；绝不终止无关进程。后台进程的阶段见输出目录`status.json`，
内部训练进度见`formal/status.json`及对应阶段`training_progress.json`。容器退出后保留，不自动删除证据。

## 构建记录

- `../tex3d_runtime/docker/openvla_build_v1.log`：Python 3.10.5不可用，未进入训练。
- `../tex3d_runtime/docker/openvla_build_v2.log`：通用依赖的flit_core无法从PyTorch专用源获得，未进入训练。
- `../tex3d_runtime/docker/openvla_build_v3.log`：PyTorch成功，egl_probe因缺少CMake失败，未进入训练。
- v4：补齐CMake，依赖安装、pip check和镜像构建通过，未开始5000轮训练。
- v5：GPU改为1，镜像构建通过；真实CPU容器检查发现OSMesa的C++运行库冲突。
  用镜像系统libstdc++后检查通过：CUDA不可见、50个初始状态、256×256×3场景图像，标准差50.34。
  日志：`../tex3d_runtime/docker/openvla_cpucheck_v5_system_cxx.log`。
- v6：把已验证的OSMesa运行库修复固化到镜像环境；算法和预算不变。
- 构建期间GPU 4被其他计算任务占用；切换GPU 1同样须通过空闲检查。
- CPU回归测试：171项通过（新增7项Docker协议/统计检查）。

参考：[NVIDIA CDI官方说明](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/cdi-support.html)。
