# D435 → AnyDexGrasp → RH56F1

离线脚本负责采图、推理和预抓取转换。新增 NERO 实物采集入口及双终端指令见
[NERO/RH56F1 运行说明](nero/README.md)，仅带 `--execute` 的采集入口允许运动。
以下命令均在 `/home/jonas/Project/AnyDexGrasp` 中运行。

## 程序与结果

| 程序 | 作用 |
| --- | --- |
| `D435/capture_scene.py` | 自动识别唯一 D435/D435i，采集对齐 RGB-D；使用 librealsense 的实际内参、畸变模型和深度比例生成点云 |
| `script/infer_grasps.py` | 读取保存的场景，用五档深度网络推理、去重、排序，保存原始候选与 RH56F1 候选转换结果 |
| `script/cgr_features.py` | 训练/推理共用的 480 维原始预测特征规范化；支持明确的角度类与位姿翻转标记 |
| `script/tests/test_offline_pipeline.py` | 无硬件测试：无效深度过滤与颜色配对、推理裁剪、对称候选解码、抓取深度偏移及现有转换器衔接 |
| `script/tests/test_cgr_features.py` | 与上游推理/训练函数数值对照、原始 logits 留存、NMS 索引追踪与空结果存取测试 |

采集输出：`color.png`（彩色图）、`depth.npy`（uint16 深度）、`camera.json`（相机参数和比例）、`scene.npy`（保留区域内所有有效观测点，N×3，米）、`colors.npy`（对应 RGB，0..1）。

当前相机服务按公共配置 `camera.crop_top_fraction=1/3` 排除顶部区域：640×480 图像的前160行
RGB与深度置零，点云同步排除这些像素；图像尺寸、像素坐标和内参保持不变。
实时预览也显示同一遮罩，`camera.json` 记录 `scene_cropped` 和 `masked_top_rows`。
修改配置后须重启 `D435/camera_stream.py`，重新采图；历史记录和回放不会自动裁剪。
独立 `D435/capture_scene.py` 同样默认排除顶部1/3，可用 `--crop-top-fraction 0` 关闭。
顶部真实障碍物也会被排除，被手遮挡的背景不会恢复；请确认目标及待检查环境位于下方2/3。

手部碰撞容忍度为 `collision.max_hit_voxels=2`：每个姿态最多允许命中2个不同的3 mm手部体素，
命中3个及以上仍拒绝；重复深度点不重复计数。这不是2 mm距离或2%的比例。
接近检查仍为40 mm、每2 mm一步；桌面净空10 mm、机械臂碰撞及IK限位不因该参数而放宽。
需要恢复严格检查时将该值设为0；不应通过持续增大阈值来绕过明显碰撞。
独立 `6_filter_scene_collisions.py` 不读取公共配置，使用相同容忍度时需显式加 `--max-hit-voxels 2`。

主采集程序新增两项候选筛选设置（仍保留最高分100个）：

- `inference.min_seed_height_mm=15`：按采图位姿和手眼标定，将**原始种子点**变换到基座系，
  在 NMS/top-k 前排除距桌面不足15 mm的候选。桌面高度使用完整场景估计，或采用 `collision.table_height_m`；
  场景点云不因该过滤删除，苹果、桌面和背景仍参与碰撞检查。薄物体需降低此值或设为 `null`。
- `collision.depth_backoffs_mm=[0,10,20]`：按分数遍历候选，每个候选依次尝试原深度、沿接近轴后退10/20 mm。
  回退量不超过网络原始抓深；每次都重新检查整手接近碰撞、IK、机械臂/手/桌面及完整路径。
  选择首个通过全部检查的方案；`extra_depth_mm` 仍保持0，网络深度只计入一次。

`screening.json.checked` 现在一行对应一次深度尝试，同一 `input_index` 可重复；记录回退量、
原始/实际抓深、失败原因及最多128个碰撞位置样本（`collision_samples_scene_m`，相机系米）。
这些点仅定位模型重叠，不是穿透深度或精确碰撞连杆标签。
成功预览显示绿色选中终点、蓝色接近起点、紫色拇指/食指参考点，以及暗红色回退前终点；
失败预览显示每个候选最后尝试的深度及黄色碰撞点。须检查较浅终点仍能夹住目标。
`selected_features.npz` 保留原始网络深度类及480维特征，另存 `source_depth_m`、`approach_offset_m`、
`effective_depth_m`；训练时应结合实际深度偏移，不能把回退后的动作标成原始深度动作。
复用历史 `--inference` 时会在已有候选内过滤并重试深度，不能补回当初 top-k 丢弃的候选；
缺少 `raw_grasps.npy` 的旧结果仅检查原姿态，并明确提示无法过滤原始种子或重试深度。

441档宽度手型（食指控制值1300..1740）及10档观测手型切换缓存可提前生成。
已有文件会校验后复用；当前完整缓存约521 MiB（NPZ+PLY，不含其他历史版本）。
仅准备缓存、不连接硬件的重复执行命令：

```bash
/home/jonas/miniconda3/envs/mujoco/bin/python -B \
  generate_mesh_and_pointcloud/rh56f1_urdf/4_build_collision_cache.py \
  --index-controls $(seq 1300 1740)
```

该命令补齐宽度档位；10档观测切换缓存由采集入口自动补齐。模型、STL、宽度表或几何生成源码
改变会使缓存失效，需重新生成；仅修改相机裁剪和碰撞容忍度不会使手部几何缓存失效。

推理输出：

- `raw_grasps.npy`：原始 GraspNet N×17，保留网络预测的抓取深度。
- `grasps.npy`：供 RH56F1 碰撞流程使用的 N×17。原始深度已一次性计入抓取中心：`t_contact = t_seed + R[:,0] * depth`；depth 列置零，两份数组的行一一对应。
- `cgr_features.npz`：所有 seed 的原始 480 维特征、角度/深度/view 元数据、分阶段筛选索引，以及与最终 N 个候选一一对应的决策输入；格式见下文。
- `rh56f1_candidates.json`：预抓取控制值、手 base_link 位姿及宽度超限等拒绝原因。
- `inference.json`：权重、推理参数、数量、坐标约定。

统一坐标系：对齐后的彩色相机光学坐标系，X 向图像右、Y 向图像下、Z 向相机前方，距离为米。手位姿不是 NERO 法兰/TCP 位姿。输入数据及输出目录应保持成套使用。

## 1. 采集

将相机固定并朝向桌面上的一个物体，建议物体距相机约 0.35–0.65 m。关闭占用相机的其他程序。

```bash
cd /home/jonas/Project/AnyDexGrasp
/home/jonas/miniconda3/envs/anydex/bin/python -B 1_own/D435/capture_scene.py \
  --output 1_own/data/scene_001 --preview
```

显示左侧彩色、右侧深度预览（黑色为无效深度）。按 **S/空格保存**，Q/Esc 取消；保存后释放相机并显示彩色点云，关闭点云窗口结束。
点云应保留物体形状和尺寸，深度/彩色轮廓基本对应；有遮挡处可能出现深度空洞。
默认 640×480、30 fps，自动识别唯一 D435；多台相机时用 `--serial 序列号`。不带 `--preview` 时预热后自动保存一帧，不打开窗口。
已有输出目录会被拒绝覆盖，重复采集请改为 `scene_002` 等新名字。

## 2. GPU 离线推理

```bash
/home/jonas/miniconda3/envs/anydex/bin/python -B 1_own/script/infer_grasps.py \
  --capture 1_own/data/scene_001 --output 1_own/data/scene_001/inference \
  --opening-margin-mm 5 --preview
```

默认权重：`logs/model/checkpoint.tar.18`，`num_depth=5`、`half_views=False`，严格加载参数。先排除开口超过 RH56F1 模型范围的候选，再去重并保留得分最高的 20 个，预览前 5 个原始二指抓取框；预览不是 RH56F1 手模型。超宽候选及原因记录在 `inference.json` 的 `width_rejected_before_nms`。
检查抓取框与物体的尺度、位置和朝向；终端显示候选总数及 RH56F1 可转换数量。
仅使用二指网络得分排序，不使用现有 Inspire 决策权重，不代表 RH56F1 抓取成功概率。

推理默认只取深度 0.25–1.0 m、5 mm 体素，最多 40000 点；碰撞仍使用完整 `scene.npy`，不删除桌面、目标物或背景。
可使用 `--z-min 0.3 --z-max 0.8`，或 `--roi -0.2 0.2 -0.15 0.15` 限定推理区域（相机 XY，米）。没有沿用原机械臂的固定工作空间/朝向过滤。
如需只看朝相机前方接近的候选，可显式加 `--min-approach-z 0.5`；默认不限制，避免假定相机安装朝向。
显存不足时可加 `--max-points 20000 --num-seed 1024` 或缩小 ROI；重新推理使用新的 `--output` 目录。

### CGR 特征保存及原仓库对应关系

该导出补齐决策模型所需的表征输入；当前仍按二指分数排序，未启用 RH56F1 学习评分器。
已有场景无需重新采集，使用原 `--capture` 和新的 `--output`（例如 `1_own/data/scene_002/inference_cgr`）重新推理即可生成特征。旧 Nx17 文件不能逆推出完整 480 维预测。

`cgr_features.npz` 用 `np.load(path, allow_pickle=False)` 读取。S 是网络输出的所有 seed 数，N 是最终导出的候选数：

| 字段 | 维度 / 含义 |
| --- | --- |
| `raw_logits` | S×480，float32；前240维 score logits，后240维 width logits；两块都按48角度×5深度展开，深度维变化最快；没有 sigmoid |
| `decoded_grasps` | S×17，每个 seed 的原生最佳候选，尚未应用 objectness、过滤、NMS、top-k；包括背景 seed |
| `seed_xyz_m`、`sparse_point_indices` | S×3 / S；相机系 seed 位置及网络稀疏输入点索引。重复采样同一个点时，不同 seed 行仍有不同身份 |
| `view_indices`、`view_scores`、`view_xyz` | S / S / S×3；网络选中的 view 编号、graspness 与方向 |
| `angle_classes` | S；原始48方向网格上的解码角度类，当前最佳对向角度位于0..23；物理角度为 `(class-12)*pi/24` |
| `depth_classes`、`depth_m` | S；原始深度类0..4及对应米值 `[0.005, 0.01, 0.02, 0.03, 0.04]`，不会因 `grasps.npy` 深度清零而丢失 |
| `objectness_mask` | S；哪些 seed 被识别为物体 |
| `decoded_seed_rows` | objectness 后的候选→全 seed 行号 |
| `table_filter_seed_rows` | 桌面种子过滤后、宽度过滤前的全 seed 行号；由主采集程序启用桌面过滤 |
| `basic_filter_seed_rows` | 有效性/分数/宽度初筛及可选接近方向限制后的全 seed 行号 |
| `width_filter_seed_rows` | RH56F1 最大开口筛选后的全 seed 行号 |
| `nms_seed_rows` | NMS 后按分数降序的全部 seed 行号，尚未截断 top-k |
| `output_seed_rows` | N；最终候选编号 i→全 seed 行号，顺序与两份最终 Nx17 完全相同 |
| `output_if_flip` | N；当前全部 false，因为 RH56F1 流程未改变候选位姿的朝向；不自动套用 UR5 的方向翻转规则 |
| `grasp_preds_features` | N×480；最终候选已按角度和翻转标记规范化的决策输入，不能再次规范化 |
| `schema_version`、`feature_convention` | 存档格式版本与特征处理约定 |

`rh56f1_candidates.json` 的转换结果/拒绝记录和推理时的超宽拒绝记录另有 `source_seed_row`，便于追踪。碰撞筛选输出的 `input_index=i` / `accepted_input_indices` 可直接索引 `grasp_preds_features[i]`；必须使用同一次运行的候选及特征文件。

```python
import numpy as np

with np.load("1_own/data/scene_002/inference_cgr/cgr_features.npz", allow_pickle=False) as cgr:
    i = 0  # grasps.npy 行号，也对应碰撞结果的 input_index
    decision_input = cgr["grasp_preds_features"][i]  # (480,)，已规范化
    seed_row = int(cgr["output_seed_rows"][i])
    original_logits = cgr["raw_logits"][seed_row]  # (480,)，原始未规范化
```

代码与[原论文仓库](https://github.com/graspnet/AnyDexGrasp)对应关系：

| 本项目位置 | 上游文件 / 函数 | 对应处理 |
| --- | --- | --- |
| `infer_grasps.py:decode_predictions(return_features=True)` | [`models/minkowski_graspnet_single_point.py`](https://github.com/graspnet/AnyDexGrasp/blob/main/models/minkowski_graspnet_single_point.py) 的 `MinkowskiGraspNet.forward`；[`robot_inspire.py`](https://github.com/graspnet/AnyDexGrasp/blob/main/robot_inspire.py) 的 `parse_preds` | 从 `stage3_grasp_features[..., :480]` 留存原始 logits，并保留 seed/view/角度/深度关系 |
| `cgr_features.py:canonicalize_grasp_features` | `robot_inspire.py:get_graspgroup_features` | 翻转时交换各块前后24个方向，然后各自按原始角度类向前循环移位 |
| 同一共享函数，供未来 RH56F1 数据加载器调用 | [`dataset/multifinger_hand.py`](https://github.com/graspnet/AnyDexGrasp/blob/main/dataset/multifinger_hand.py) 的 `MultifingerDataset.__getitem__` | 对齐训练与推理处理；上游训练 JSON 角度类型需先换算成 `12+2*angle_type`，不能当作原始48方向类直接传入 |
| `infer_grasps.py:nms_with_seed_rows`、`prepare_feature_export` 及 NPZ 写盘 | 上游沿筛选/排序同步传递 `grasp_features` 的流程 | 本项目新增独立 NPZ 与索引追踪，确保 NMS/排序后特征不串行 |

后续训练时可直接使用已规范化的 `grasp_preds_features`；或将 `script/` 加入模块搜索路径，导入 `canonicalize_grasp_features(raw_logits, angle_classes, if_flip)`，由原始预测重新生成。该函数只转换特征，不改变手位姿；只有实际进行相应位姿翻转时才传 true。
这次补齐的是特征接口，不包含成功标签、抓型/额外深度标签、RH56F1 数据加载器或评分器训练。

## 3. 整手缓存与碰撞筛选

手部建模、选点及缓存说明统一见 [RH56F1 前置准备](../generate_mesh_and_pointcloud/rh56f1_urdf/README.md)。

仅当终端 `RH56F1 convertible` 大于零时继续。首次按用到的档位生成缓存可能需要一些时间，后续复用。

```bash
/home/jonas/miniconda3/envs/mujoco/bin/python -B \
  generate_mesh_and_pointcloud/rh56f1_urdf/4_build_collision_cache.py \
  --input-grasps 1_own/data/scene_001/inference/grasps.npy --opening-margin-mm 5

/home/jonas/miniconda3/envs/anydex/bin/python -B \
  generate_mesh_and_pointcloud/rh56f1_urdf/6_filter_scene_collisions.py \
  --scene 1_own/data/scene_001/scene.npy \
  --grasps 1_own/data/scene_001/inference/grasps.npy \
  --opening-margin-mm 5 \
  --output 1_own/data/scene_001/inference/collisions.json
```

推理、缓存、筛选三处的开口裕量保持一致；5 mm 是初始可调参数，尚未经过真实抓取验证。
对适配后的 `grasps.npy` 使用默认 `--approach-offset-mm 0`，不要再次叠加源抓取深度。
碰撞输出包含 `accepted_input_indices`、`collision_input_indices`、`conversion_rejected` 和完整候选信息。
原始抓取对二指夹爪的 180° 对称去重并不保证非对称 RH56F1 已找到最佳手掌朝向；目前是单抓型首次离线验证。

## 4. 查看 RH56F1 整手结果

从 `collisions.json` 的 `accepted_input_indices` 选一个原始候选编号，用下面命令将 `0` 改为该编号。若没有保留候选，从 `checked_candidates` 的 `input_index` 中选一个查看被剔除的原因。

```bash
/home/jonas/miniconda3/envs/anydex/bin/python -B \
  generate_mesh_and_pointcloud/rh56f1_urdf/6_filter_scene_collisions.py \
  --scene 1_own/data/scene_001/scene.npy \
  --grasps 1_own/data/scene_001/inference/grasps.npy \
  --opening-margin-mm 5 \
  --output 1_own/data/scene_001/inference/collisions.json --preview-index 0
```

灰色场景、蓝色接近起点；终点绿色表示路径通过，红色表示路径或终点发生碰撞。模型指腹中心应对准候选抓取位置，开口应能包围目标。全部剔除也可能合理，需要看实际几何后判断。
这一步仅检查可见点云上的整手预抓取与离散直线接近路径；未检查闭合、不可见区域、机械臂碰撞和可达性。

## 无硬件测试

```bash
/home/jonas/miniconda3/envs/anydex/bin/python -B -m unittest discover \
  -s 1_own/script/tests -p 'test_*.py' -v
```
