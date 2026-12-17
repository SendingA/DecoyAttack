# OpenVLA 扩展 Object 入篮任务

`libero_object_extended` 保留标准 Object 的 task ID 0–9，按顺序追加 10–14。
所有新任务基于原 task 0 场景，保留原有七个物体，增加一个目标物体，并要求将它放进篮子。

| task ID | 新增目标 | 实例名 |
| --- | --- | --- |
| 10 | 饼干 | `cookies_1` |
| 11 | 爆米花 | `popcorn_1` |
| 12 | 奶酪通心粉 | `macaroni_and_cheese_1` |
| 13 | 番茄酱 | `ketchup_1` |
| 14 | 橙汁 | `orange_juice_1` |

模型收到的 `task.language` 指定新目标，BDDL 成功条件统一为
`In(新增目标, basket_1_contain_region)`。原目标 alphabet soup 入篮不会完成新任务，
仅抓住或抬起新目标也不算完成。

## 项目命令

在 VLADecoy 根目录执行；相对参数始终从项目根目录解析。
从其他工作目录用入口文件的绝对路径调用也会使用相同的项目路径。

```bash
# 无需加载模型，列出新增任务、原ID范围和指令
./vladecoy object-tasks list

# 使用已生成的任务，按新指令进行普通OpenVLA闭环评估
./vladecoy object-tasks evaluate --task-ids 10-14 --gpu 3 \
  --output outputs/runs/object_pick_place_eval_new
```

`evaluate` 执行评估；默认每个任务一个回合，最多 280 个策略步，另有 10 个静置步。
`--state-id 0 --episodes 3` 会使用三个已生成初始状态。可用 `--task-ids 0,10-14`
同时测一个原任务和五个新任务。`--gpu` 是物理 GPU 编号，应选择空闲设备。
输出必须是新目录，已有结果会保留。

重新构建任务以及每任务三个状态、预览和仿真校验：

```bash
./vladecoy object-tasks build --gpu 3 --num-states 3 \
  --output outputs/object_pick_place_tasks_new

./vladecoy object-tasks validate --gpu 4 \
  --tasks-dir outputs/object_pick_place_tasks_new \
  --output outputs/object_pick_place_goal_validation_new
```

`validate` 检查原目标入篮为假、新目标入篮为真、恢复状态为假；再让新增物体从篮上方
被动落下，确认它能稳定容纳。这个状态干预测试用于检查任务条件与物理尺寸，
不代表机械臂自主抓取成功。自主结果以 `evaluate` 的视频、逐步记录和 `summary.json` 为准。

## 本地资源和实现

| 内容 | 项目内路径 |
| --- | --- |
| Python | `environment/conda_envs/tex3d-docker-v6/bin/python` |
| Object checkpoint | `assets/models/openvla-7b-finetuned-libero-object/` |
| LIBERO | `assets/conda_docker_exact_v1/vendor/libero/` |
| OpenVLA 模型实现 | `assets/conda_docker_exact_v1/vendor/openvla/` |
| 已有普通推理 helper | `vendor/tex3d/openvla/` |
| 新任务定义与加载器 | `src/vladecoy/object_tasks/` |
| 命令适配 | `src/vladecoy/object_tasks_cli.py` |

命令自动使用项目的动态库和隔离配置。`--python` 可选择已按项目方法恢复的其他环境。
无需旁边的 tex3d 项目或 tex3d_runtime 目录。推理启动时核对实际模块来源，
并将相对路径记录在评估摘要中。动作反归一化仍使用 checkpoint 的 `libero_object` 统计。

三个 worker 脚本位于 `scripts/build_extended_object_tasks.py`、
`scripts/validate_extended_object_goals.py` 和 `scripts/run_extended_object_eval.py`；
优先用上面的项目命令运行，以便在 Python 启动前设置正确的动态库路径。

新任务通过 `from vladecoy.object_tasks import ExtendedObjectSuite` 加载，常用接口包括
`get_task`、`get_task_bddl_file_path`、`get_task_init_states` 和 `make_env`。
`register_extended_suite(目录)` 可将其注册为 `libero_object_extended`。
标准 `libero_object` 注册和历史十任务的重算、复现规则保持原样。
`replay` 和 `decoy` 的历史 profile 不会自动包含新任务。

## 产物和验证范围

默认任务包在 `outputs/object_pick_place_tasks/`：

- `manifest.json`：ID、指令、源任务及产物摘要；路径相对任务包。
- `bddl/`：五个新增任务描述。
- `init_states/task_ID.npy`：每任务三个对应新模型的仿真状态。
- `previews/all_tasks.png`：绿色框标出的新增目标。
- `validation.json`：状态加载、无动作步进、可见性和接触检查。

新自由物体改变了仿真状态长度，因此不能原样使用旧任务的 `.pruned_init`。
生成的 `.npy` 已匹配扩展场景；代码保留 `tex3d_extended_object_pick_place_v1`
这个 manifest 格式名称，以兼容改进移植前的任务包。

入篮正负和被动放置结果在 `outputs/object_pick_place_goal_validation/report.json`。
本次移植的集成验证摘要在 `outputs/validation/object_tasks_integration.json`。
模型 smoke 只检验任务加载、正确指令、动作产生及执行，不估计成功率。

本次已通过 55 项既有及新增回归测试；共享入口更新后又复查了 14 项任务相关测试。
五个新任务共十五个初态及全部入篮判定检查通过。项目内真实 OpenVLA 对原 task 0 和
新 task 10–14 各执行两个策略动作，共十二次动作、零运行错误；六段 smoke 视频均可读取。
从其他工作目录调用项目命令也已验证。

此前在来源项目中，现有 Object checkpoint 对这五个任务各运行一个完整回合，
结果为 0/5 成功、五个 280 步超时、零运行错误；原 task 0 对照成功。
这属于来源项目的试跑证据，本次移植不会让模型自动获得新任务能力，也没有训练模型。

完整回归测试可执行：

```bash
PYTHONPATH=src environment/conda_envs/tex3d-docker-v6/bin/python -B \
  -m unittest discover -s tests -v
```
