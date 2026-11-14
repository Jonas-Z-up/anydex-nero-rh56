# NERO + D435 + RH56F1 采集入口

公共参数是 `1_own/config/nero_rh56f1.json`：手局部 Z 安装旋转 **180°**，
观测关节角 **[0,0,0,60,0,0,85]°**；采图手型为
**[1740,1740,1740,1740,1350,1800]**，预抓取准备手型为
**[1740,1740,1740,1740,1350,900]**。直接使用
`../nero_calibration_build_ws/results/2026-11-14_11-59-12_calibration.json`，
四元数顺序 xyzw，距离米。不重新标定、不加经验位移补偿。

以下命令在 `/home/jonas/Project/AnyDexGrasp` 执行。首次建议 `--once`。
本次完成的是源码、离线测试与 MuJoCo 检查，未实际连接相机、CAN 或串口，未进行真机抓取。

## 1. 查看修改后的臂手姿态

```bash
cd /home/jonas/Project/AnyDexGrasp
/home/jonas/miniconda3/envs/mujoco/bin/python -B 1_own/nero/observe/observe_pose.py
```

显示从零位到 J4=60°、J7=85° 的运动学预览。保存的图片：
[front](observe/images/observe_yaw180_j7_85_front.png)、
[back](observe/images/observe_yaw180_j7_85_back.png)、
[side](observe/images/observe_yaw180_j7_85_side.png)。
180° 已写入公共装配模型，预览和执行都读取同一变换，避免旋转两次。
独立手几何仍在自己的 base_link 坐标内。

```bash
/usr/bin/python3 -B 1_own/collect_rh56f1_grasp_data.py --check-config
```

预期打印 180°、85°、指定标定路径、法兰到相机/手的矩阵；不连接设备。

## 2. 首次准备：投放位和观测位

配置中的 CAN 为 `can0`、1 Mbps，手为 `/dev/ttyUSB0`、115200、ID=1，
相机序列号 `263122074935`。按实际设备修改。CAN 未启用时先执行：

```bash
sudo ip link set can0 up type can bitrate 1000000
```

已将用户实机确认的投放关节角写入 `arm.drop_joints_deg`（度）：

```text
[-3.88, -4.80, 73.87, 90.78, 2.85, 6.03, -12.46]
```

不再要求首次示教投放位。若以后需要更换投放位置，可先用 GUI 调整，关闭 GUI，再读取新角度：

```bash
bash '/home/jonas/Project/NERO&RH56F1/nero+rh56+ctrl/启动GUI.sh'
# 在 GUI 中调整投放位，随后关闭 GUI
/usr/bin/python3 -B 1_own/nero/robot_worker.py --teach-drop-current
```

第二条命令只读取状态，把角度保存到公共 JSON 的 `arm.drop_joints_deg`，
不发送使能、运动或张手指令。当前已配置截图中的位置，无需执行该更新命令。
首次采集前用 GUI 将机械臂放到 **[0,0,0,60,0,0,85]°**，
手六通道设为 **[1740,1740,1740,1740,1350,1800]**，关闭 GUI。
GUI 的 observe 预设已同步为 J7=85°；界面手角若以度显示，则对应
**[174,174,174,174,135,180]°**。相机位于手下，观测时拇指旋转到1800以避免遮挡。
运行时不同时使用 GUI 写 CAN/串口。

“观测位附近”不够：实际反馈的每个关节需在目标的 **±1°** 内，手反馈需在目标的±25单位内。
例如 J7=97.17° 超过当前模型/配置的90°上限，也不符合85°观测目标，程序会报错退出。
启动时先检查实际姿态，再加载网络；不会自动把臂手移动到观测位。

真实执行和预览都使用已配置的投放位，并检查到投放位、返回观测位的路径。
第一轮手动设置观测位，之后每轮执行结束自动返回观测位。

## 3. 两个终端启动

终端一：

```bash
cd /home/jonas/Project/AnyDexGrasp
/home/jonas/miniconda3/envs/anydex/bin/python -B 1_own/D435/camera_stream.py
```

默认弹出实时图像：左侧 RGB，右侧与 RGB 对齐的深度伪彩色（0～1.5米，黑色为无效深度）。
打印 `D435 ready: .../1_own/run/d435.sock` 后保持运行；不需要手动按键拍摄。
`--preview` 仍可显式开启窗口；无桌面的环境用 `--no-preview`，只运行快照服务。
显示图像需从图形桌面的终端启动；未检测到 DISPLAY/WAYLAND_DISPLAY 会提示原因。
旧版不加 `--preview` 不显示图像是预期行为；若显式开启后仍没有窗口，应查看终端错误。
相机进程独占 D435，持续采集；收到主程序请求后保存新帧。
不需要启动 ROS、标定相机节点或原 `realsense.py`。
Q/Esc、关闭图像窗口或 Ctrl+C 会退出相机服务并删除 socket；采集期间保持相机窗口打开。
若异常退出留下 socket，确认没有相机进程后再删除该文件重启。

终端二先只预览：

```bash
cd /home/jonas/Project/AnyDexGrasp
/home/jonas/miniconda3/envs/anydex/bin/python -B 1_own/collect_rh56f1_grasp_data.py --once
```

预期自动完成：读取臂手反馈并检查观测位 → 等待稳定 → 请求新 RGB-D →
检查采图前后臂是否移动 → GPU 推理 → 必要时自动补建碰撞缓存 → 整手/桌面/可达性及路径筛选 →
选择最高分可用候选 → 显示整手、机械臂骨架、法兰路径和桌面高度。
预览中橙色为采图手型1800，青色为观测位置上的准备手型900；两者均在仿真中显示。
关闭预览后保存记录并退出，**不使能或移动臂手**。
`--once` 的含义只是“一轮后退出”，不代表执行抓取；手仍保持1800，实际不会自动切换到900。
启动时会打印当前为只读预览模式。
网络每次启动加载一次，连续采集时不每轮重载。

确认图片、桌高和候选后，真实单轮采集：

```bash
/home/jonas/miniconda3/envs/anydex/bin/python -B 1_own/collect_rh56f1_grasp_data.py --execute --once
```

主程序自动启动 `/usr/bin/python3` 硬件 worker，不需第三个常驻终端。
预览窗口关闭后，终端输入 **e 执行 / s 跳过 / q 退出**。输入 e 后按 5% 臂速运行：

1. 已用1800手型采图；确认方案后，机械臂保持观测位，手先切到固定准备手型900。
2. 手到候选查表得到的开口（第六通道仍是900）。
3. 分段关节运动到预接近位，再 `move_l` 沿抓取轴进入终点，默认接近距离40 mm。
4. 按固定 `Thumb_Index` 配置闭合并等待反馈稳定。
5. `move_l` 原路撤回，分段关节运动到截图配置的投放位。
6. 用固定准备手型900张手释放，以该手型返回观测位。
7. 机械臂在观测位停住后，手恢复1800，为下一轮拍摄让出相机视线。
8. 人工输入 **1 成功 / 2 失败 / 3 丢弃记录 / 4 退出**。

采图成功后仍会先推理、预览并等待 e；只在确认执行时才切换真实手型。
无候选、跳过或退出时，手保持1800，不需要额外恢复动作。

去掉 `--once` 后，回车开始下一轮。程序自动采图、选姿态和执行；
人负责布置物体、查看方案、确认执行和标注结果。手被物体阻挡不等于成功，必须人工标注。
Ctrl+C、反馈过期、超时或设备报错会中止流程并请求臂急停/手暂停，
不在异常后自动张手、回位或解除急停。检查实物后通过原 GUI/设备操作恢复。

## 4. 不连接硬件的回放

```bash
/home/jonas/miniconda3/envs/anydex/bin/python -B 1_own/collect_rh56f1_grasp_data.py \
  --replay 1_own/data/scene_002 \
  --inference 1_own/data/scene_002/inference --once
```

复用历史推理，不加载 GPU 或设备驱动；也可用系统 Python 并加 `--no-preview` 作无窗口检查。
历史数据没有采图时的法兰反馈时，
明确假设当前观测位，仅供流程检查；可能因为旧位姿/新安装关系不同而没有可行候选。
新记录可加 `--capture-state 路径/capture_state.json` 使用当时反馈。
回放禁止驱动真机，永远不生成真实训练标签。

## 数据与筛选范围

默认目录：`1_own/data/rh56f1_trials/时间_编号/`。
保存 RGB-D、完整场景、实际相机内参/比例/帧号/时间、采图时法兰、
原始和适配候选、480维 CGR 特征、候选筛选原因、选中输入/seed 索引、
目标法兰/关节路径、控制值、逐阶段执行日志、人工标签，以及标定/配置/模型/缓存版本。
`trial.json.training_label` 只有真实执行完成且人工选择1/2时才是 true/false。
跳过、设备故障、无候选、丢弃及模拟数据均为 null。
旧数据缺少 CGR 特征只能回放，不能当新采集数据直接训练。

已有 `grasps.npy` 已计入网络深度，主循环要求 depth=0，**不重复加深度**；
首版固定 `extra_depth_mm=0`。仍使用二指网络分数排序，没有加载 Inspire 手专用决策权重。
六通道闭合默认 `[1740,1740,1740,1100,1350,900]`，只弯食指；
速度、力阈值在 JSON 的 hand 段，需要通过实物核对该预设。

碰撞筛选保留完整观测场景；检查整手预抓取开口沿40 mm接近路径的占用，
加入水平桌面和10 mm手部净空、受限连续 IK、采样关节路径及机械臂胶囊近似。
新增对1800→900及恢复过程的中间手型采样检查；执行也按同一手型序列逐步下发并检查反馈。
这类采图手型不属于 `Thumb_Index` 宽度查表，使用单独的完整六通道几何缓存，
不会把1800错误地当作900的模型来检查。首次运行会自动补建这些缓存。
自动估桌高要求基座 Z 竖直且看见足够大的水平桌面；预览中的黄色框显示估计高度。
估计不符时配置 `collision.table_height_m` 为实测桌面在基座系的高度（米）。
首次闭环的筛选**尚未建模指头闭合、被抓物体、相机/连接件和不可见空间**，
机械臂胶囊也不是精确网格碰撞。固件 `move_l` 的冗余关节解若偏离已检查分支会中止。
现有标定的历史验证约7.8 mm位置一致性 RMS，不等同于绝对精度；
本轮按指定标定使用，10 mm净空不代表已覆盖所有定位误差。

## 程序对应

| 文件 | 职责 |
| --- | --- |
| `config/nero_rh56f1.json` | 全局参数、设备、标定、姿态、闭合/投放位 |
| `D435/camera_stream.py` | 持续相机与新帧快照 |
| `collect_rh56f1_grasp_data.py` | 推理、筛选、预览、执行确认、人工标注主循环 |
| `script/infer_grasps.py` | 保留原离线 CLI，新增可复用的常驻模型 |
| `nero/config.py`、`transforms.py` | 配置校验、安装与手眼坐标转换 |
| `nero/kinematics.py`、`planning.py` | SDK 一致的 FK、受限 IK、路径与桌面筛选 |
| `nero/robot_worker.py`、`rpc.py` | 硬件隔离、反馈检查、串行执行与错误中止 |
| `nero/observe/observe_pose.py` | 统一参数的 MuJoCo 显示/PNG 输出 |
| `nero/tests/test_collection.py` | 无硬件回归及完整模拟采集测试 |

外部同步文件：`NERO&RH56F1/simulation/models/nero_rh56f1_alignment.xml`、
`nero_rh56f1_contact.xml` 的手安装旋转；`simulation/scripts/preview_nero_right_hand.py`
的生成默认参数；`nero+rh56+ctrl/设备配置.yaml` 的 observe 预设。
alignment 保留原9 mm手基座偏移，contact 保留原0 mm，不混用两者安装平移。

测试命令（不连接硬件）：

```bash
/home/jonas/miniconda3/envs/mujoco/bin/python -B -m unittest discover -s 1_own/nero/tests -v
/home/jonas/miniconda3/envs/anydex/bin/python -B -m unittest discover -s 1_own/script/tests -v
/home/jonas/miniconda3/envs/mujoco/bin/python -B -m unittest discover -s generate_mesh_and_pointcloud/rh56f1_urdf/tests -v
```
