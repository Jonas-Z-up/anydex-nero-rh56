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

配置中的 CAN 为 `can0`、1 Mbps，手为
`/dev/serial/by-id/usb-1a86_USB_Serial-if00-port0`、115200、ID=1（与原 GUI 配置一致），
相机序列号 `263122074935`。按实际设备修改。CAN 未启用时先执行：

```bash
sudo ip link set can0 up type can bitrate 1000000
```

手串口优先使用上述固定路径；缺失时等待最多5秒，并通过 VID:PID `1a86:7523`
查找唯一 CH340 适配器，可处理 `ttyUSB0` 变成 `ttyUSB1` 或 by-id 链接延迟出现。
不向候选设备发送探测指令；选定后仍需通过 RH56F1 寄存器反馈检查才能使能机械臂。
若有多个 CH340 则拒绝猜测；请填写唯一的 `/dev/serial/by-path/...` 并设 `hand.auto_detect_port=false`。
连接后若 USB 掉线，停止本轮，不在运动中自动重连恢复。

本机排查记录（2026-11-14）：内核多次记录 CH340 `USB disconnect`、`urb stopped: -32`，
且发生过 `ttyUSB0`/`ttyUSB1` 变化；23:05设备恢复，配置路径存在。`brltty` 已 masked/inactive。
`lsusb -t` 显示 D435、CH340 和 CAN 适配器共享 USB 2.0 480M 分支；
这说明存在断连和共享链路，不能仅凭日志确定是供电、线缆、接触还是主动拔插。
优先将 D435 用合适的 USB 3 数据线直连电脑 USB 3 口，再将串口/CAN 接稳定的供电扩展坞，
固定接口、检查 RS485 转换器 USB 线及接头。D435 能识别并不代表其他 USB 设备同时在线。
以下命令只读，不会使能或移动硬件：

```bash
ls -l /dev/serial/by-id/ /dev/serial/by-path/
/usr/bin/python3 -m serial.tools.list_ports -v
lsusb -t
journalctl -k --grep='usb|ch341|brltty' -n 60 --no-pager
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
运行采集程序时**不启动 GUI**。实时 `--once` 会独立连接设备并自动使能，
从观测位附近，以 `arm.speed_percent`（当前10%）速度连续 `move_j` 归位到 **[0,0,0,60,0,0,85]°**，
随后将手六通道调整为 **[1740,1740,1740,1740,1350,1800]**。
相机位于手下，观测时拇指旋转到1800以避免遮挡。

各关节起始反馈须距观测目标 **不超过30°**，且在配置限位内（J7回限例外见下）
（`arm.observation_max_delta_deg`）；超出时拒绝自动使能/归位。
不要求从零位开始；零位 J4 距目标60°，不满足本次归位范围。
根据固件1.21实机诊断，J2配置修正为模型/控制器共同允许的 `[-99.69,99.69]°`。
J7常规命令/模型限位仍为±90°；仅实时 `--once` 的观测准备允许额外10°的起点反馈，
由 `arm.observation_j7_recovery_margin_deg` 控制，不用于抓取、IK或普通目标命令。
若 J7 在90°以外但不超过100°，且其他起始检查通过：自动使能反馈正常后，
先以1%速度向内发送单个合法目标（默认85°），保持其余六轴，成功后恢复10%速度连续归观测位。
这一回限指令是特例，不按2°分段，否则会生成90°以上的非法中间目标。
回限监测反向越界、其他轴漂移、过期反馈和故障；最多15秒，控制器拒绝/超时即停止，不重试、不修改控制器限位。
正常运动中的 `motion_status=1` 表示未到目标，不单独当作硬件故障。
本程序运动等待及进入手型准备前的稳定等待会处理该状态；持续未到位则超时停止，不提前采图。
真实故障、失能、过期反馈及碰撞筛查失败仍按异常处理。
MOVE_J/MOVE_L及J7回限只用发令之后新收到的关节、法兰、状态反馈确认到位，
要求状态恢复0且连续稳定至少 `arm.settle_s`（当前0.6秒，最低0.3秒）；旧帧不能作为新命令完成依据。
`move_j` 要求关节到位；`move_l` 按末端3 mm/2°及控制器到位判定，不再强求匹配本地冗余IK的0.3°关节终点。
自由空间保留2°碰撞筛查采样，每段仅下发一个官方 `move_j` 终点，终点才停稳。
本地插值和IK路径仅用于筛查，不是下发给控制器的轨迹；实际轨迹由控制器生成。
不再要求七轴保持相同运动进度，也不要求 `move_l` 匹配本地冗余IK分支；删除1° corridor检查及运动中的本地FK/反馈交叉诊断。
抓取期间继续筛查实测构型。采样筛查不能保证控制器整条实际轨迹无碰撞。
接近/撤离按 `arm.approach_speed_percent`（当前5%，上限5%）运行；从实测构型重建并复核路径，闭合前先复核撤离路径。
放置/返回也从实际关节状态重新采样并检查，保持原碰撞阈值、桌面余量和限位。
执行日志记录各段速度、参考路径及完成状态，超时追加 `motion_timeout`；取消周期性运动诊断日志。
`command` 只表示参考路径已生成；实际调用 SDK 后才记录 `command_sent`。
碰撞拒绝只追加一次 `path_rejected`，区分运动前检查与实测反馈检查，保存触发关节角、
反馈时间戳、使能/运动状态；手部占用拒绝还保存命中体素数，供离线复现。
机械臂连接直接使用官方 `pyAgxArm` 工厂、固件适配和接收线程，不再接入GUI记录器的快照回调。
硬件子进程默认复用已验证的GUI环境 `NERO&RH56F1/nero+rh56+ctrl/.venv/bin/python`，
其中 `python-can==4.3.1`、`pyAgxArm` 固定于 `d90e234`。外层 anydex Python 只负责采集/推理。
`sdk_path: null` 使用该环境已安装的SDK；显式填写路径时仍允许覆盖。避免混用系统 `/usr/bin/python3` 的 `python-can==3.3.2`。
连接检查仍要求新鲜的控制器法兰反馈；GUI仅显示缺失值，不以此拒绝关节控制，两者启动条件不同。
使能失败会在 `observation.jsonl` 中记录 `enable/failed` 及当时各驱动器缓存的错误位和电压，
记录发生在急停之前；不清除或忽略控制器的 `OTHER_ERR(0x0A)`。
固件查询最多尝试3次（每次等待1秒，失败后间隔1秒）；无法识别版本时仍停止。
只读 `--diagnose` 是手动工具，不参与正常采集。
启动连接最多等待5秒取得有效反馈，超时显示具体缺失项或反馈年龄；实际故障立即退出。
尚未开始使能/运动时，启动检查失败只断开连接，不因传入 `--execute` 就向设备写急停。
开始使能后发生异常仍执行停止。已有手部或机械臂急停不会因重启脚本自动解除。
再次启动时，若七轴已使能且状态正常，跳过重复使能；若各轴在观测位±1°内，跳过重复归位；
若手反馈在1800观测手型±25单位内，跳过重复手型写入。跳过归位后仍等待新反馈稳定再采图。
终端会输出三项“跳过重复…”提示，日志保留 `skipped` 事件，正常输入 q 的断开行为保持不变。
归位发生在采图前，**没有本轮点云的障碍物/桌面碰撞检查**，须先确认归位及手型调整空间畅通。
相机服务和网络先就绪，再开始使能/运动。到位后各轴需在目标±1°内、手反馈在目标±25单位内才采图。
启动未使能且仅报告 `JOINT_BRAKE_NOT_RELEASED(0x06)` 时允许先读取位置、检查30°范围；
这不是角度超限。自动使能后须反馈恢复正常且七轴全部使能才会运动，最多再等待3秒；
仍未释放抱闸则停止。其他故障、错误位、过期反馈等仍拒绝继续，不通过放宽归位范围绕过。

真实执行和预览都使用已配置的投放位，并检查到投放位、返回观测位的路径。
未加 `--once` 的原连续模式仍要求启动时预先处于观测状态；执行完成后自动返回。

遇到 J2/J7 超限时，先运行只读诊断（不启动 GUI，无需启动相机服务）：

```bash
cd /home/jonas/Project/AnyDexGrasp
/home/jonas/miniconda3/envs/anydex/bin/python -B 1_own/collect_rh56f1_grasp_data.py --diagnose
```

仅连接 NERO，读取固件、当前七轴角度、使能/状态、控制器限位，并对照程序、SDK、模型限位。
不连接灵巧手或相机，不加载推理网络；不发送使能、运动、失能、急停或限位修改指令。
即使反馈角度超出程序限位，也会原样显示；反馈缺失/过期、控制器限位读取失败会明确标注，不猜测。
每轴控制器查询最多等待约1秒，结果保存到 `1_own/data/nero_diagnostics/*.json`。
SDK 限位开关仅表示本次诊断 SDK 连接的检查开关，SDK 默认数值不能视为控制器实际限位。
J2=-24.80°在更新后的范围内；J7≈97°可按上述观测专用回限步骤处理。
固件是否接受越界起点向内回退仍需实机验证，离线测试不构成该行为已获硬件验证。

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

终端二：自动归位并预览（会移动真机，不抓取或放置）：

```bash
cd /home/jonas/Project/AnyDexGrasp
/home/jonas/miniconda3/envs/anydex/bin/python -B 1_own/collect_rh56f1_grasp_data.py --once
```

预期自动完成：检查相机服务、臂手反馈和30°起始范围 → 加载网络 →
自动使能 → 10%连续归观测位 → 手调整为1800观测手型 → 等待稳定 → 请求新 RGB-D →
检查采图前后臂是否移动 → GPU 推理 → 必要时自动补建碰撞缓存 → 整手/桌面/可达性及路径筛选 →
选择最高分可用候选 → 显示整手、机械臂骨架、法兰路径和桌面高度。
预览中橙色为采图手型1800，青色为观测位置上的准备手型900；两者均在仿真中显示。
关闭三维预览后保存记录，**保持硬件连接并持续检查臂手状态，等待终端输入 `q` 并回车才正常退出**。
即使没有可行候选，也会等待 q。等待期间失能/偏离观测位/反馈报错会异常停止，不自动重使能。
全部候选被拒绝时，默认仍弹出 Open3D **诊断预览**：灰色场景、红色最高分的前5个被拒绝候选、
橙色1800观测手型、青色900准备手型、黄色桌面轮廓；终端逐项输出拒绝原因与分数。
红色候选仅供定位问题，不作为执行方案；碰撞、IK、关节限位筛选条件不因预览而放宽。
使用 `--no-preview` 时不打开窗口。
已保存的无可行候选记录可直接查看，无需相机服务、GUI、网络推理或机械臂连接：

```bash
/home/jonas/miniconda3/envs/anydex/bin/python -B 1_own/collect_rh56f1_grasp_data.py \
  --view-trial 1_own/data/rh56f1_trials/20261114_232006_19138f
```

此入口仅读取保存的场景、推理结果、筛选结果和配置及其引用的标定/几何文件，不重新筛选、不移动真机。
正常退出只断开通信，不发送失能、急停或回零；断连后是否持续保持使能须以实机固件表现确认。
终端输入关闭（EOF）/Ctrl+C 属于异常停止，不当作 q；意外丢失主进程连接时 worker 也会请求停止。
`--once` 会进行上述观测准备运动，**不执行预抓取、合拢、抬升或放置**；手保持1800，不切换到900。
回放 `--replay ... --once` 保持离线，不连接真机，也不需要 q。
网络每次启动加载一次，连续采集时不每轮重载。

确认图片、桌高和候选后，真实单轮采集：

```bash
/home/jonas/miniconda3/envs/anydex/bin/python -B 1_own/collect_rh56f1_grasp_data.py --execute --once
```

主程序自动启动 `/usr/bin/python3` 硬件 worker，不需 GUI 或第三个常驻终端。
实时 `--execute --once` 也会先自动使能及归观测位；只有后续抓取/放置需要输入 e。
预览窗口关闭后，终端输入 **e 执行 / s 跳过 / q 退出**。自由空间臂速10%，接近/撤离5%：

1. 已用1800手型采图；确认方案后，机械臂保持观测位，手先切到固定准备手型900。
2. 手到候选查表得到的开口（第六通道仍是900）。
3. 连续 `move_j` 到预接近位，再 `move_l` 沿抓取轴进入终点，默认接近距离40 mm。
4. 按固定 `Thumb_Index` 配置闭合并等待反馈稳定。
5. 从实际关节构型检查 `move_l` 撤离路径，再连续 `move_j` 到配置的投放位。
6. 用固定准备手型900张手释放，以该手型返回观测位。
7. 机械臂在观测位停住后，手恢复1800，为下一轮拍摄让出相机视线。
8. 人工输入 **1 成功 / 2 失败 / 3 丢弃记录 / 4 退出**。

采图成功后仍会先推理、预览并等待 e；只在确认执行时才从1800切换到900准备抓取。
无候选、跳过或退出时，手保持1800，不需要额外恢复动作。

去掉 `--once` 后，回车开始下一轮。程序自动采图、选姿态和执行；
人负责布置物体、查看方案、确认执行和标注结果。手被物体阻挡不等于成功，必须人工标注。
Ctrl+C、反馈过期、仍在运动的超时或设备报错会中止流程并请求臂电子急停/手急停（1131写1）；臂电子急停可能阻尼下沉。
运动前的路径检查拒绝，或已确认静止的到位判定超时，会再次验证正常、已使能、已到位、
关节静止的新反馈持续至少0.6秒；通过后暂停手（1130写1），保留臂使能并退出。
首段 transit 的实测起点路径在手型切换前先检查；各段发送前仍重新检查。
运动中的碰撞拒绝仍请求急停，不将它当成运动前的方案拒绝；保留使能不代表能暂停正在执行的目标。
SDK没有经实机验证的通用带保持暂停接口；无法确认静止时仍请求急停，不尝试用新目标覆盖正在运动的指令。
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
实时单轮的归位/手型准备另存 `observation.jsonl`；正常收到 q 后记录 `normal_exit_confirmed=true`。
`trial.json.training_label` 只有真实执行完成且人工选择1/2时才是 true/false。
跳过、设备故障、无候选、丢弃及模拟数据均为 null。
旧数据缺少 CGR 特征只能回放，不能当新采集数据直接训练。

已有 `grasps.npy` 已计入网络深度，主循环要求 depth=0，**不重复加深度**；
`extra_depth_mm=0`，每个候选另按 `depth_backoffs_mm=[0,10,20]` 尝试较浅终点；
回退不超过原始抓深，每次重新经过碰撞、IK和完整路径筛选，首个全部通过者用于预览。
推理在取前100个之前默认排除距桌面不足15 mm的原始种子点（`min_seed_height_mm`，薄物体需降低或设为 `null`），
完整碰撞场景保持不变。仍使用二指网络分数排序，没有加载 Inspire 手专用决策权重。
`screening.json.checked` 按深度尝试记录，可有重复候选编号；终端打印选中回退量。
预览紫色球标出指腹参考点，暗红色表示回退前终点；需确认浅抓仍能形成有效夹持。
选中记录和 `selected_features.npz` 分别保存实际深度偏移，原始网络特征/深度类保持可追溯。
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
