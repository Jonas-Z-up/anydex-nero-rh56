# D435 → AnyDexGrasp → RH56F1 离线流程

本目录新增代码只采集图像、进行候选推理和预抓取转换，不导入机器人或手的驱动，不执行运动。
以下命令均在 `/home/jonas/Project/AnyDexGrasp` 中运行。

## 程序与结果

| 程序 | 作用 |
| --- | --- |
| `D435/capture_scene.py` | 自动识别唯一 D435/D435i，采集对齐 RGB-D；使用 librealsense 的实际内参、畸变模型和深度比例生成点云 |
| `script/infer_grasps.py` | 读取保存的场景，用五档深度网络推理、去重、排序，保存原始候选与 RH56F1 候选转换结果 |
| `script/tests/test_offline_pipeline.py` | 无硬件测试：无效深度过滤与颜色配对、推理裁剪、对称候选解码、抓取深度偏移及现有转换器衔接 |

采集输出：`color.png`（彩色图）、`depth.npy`（原始 uint16 深度）、`camera.json`（相机参数和比例）、`scene.npy`（所有有效观测点，N×3，米）、`colors.npy`（对应 RGB，0..1）。

推理输出：

- `raw_grasps.npy`：原始 GraspNet N×17，保留网络预测的抓取深度。
- `grasps.npy`：供 RH56F1 碰撞流程使用的 N×17。原始深度已一次性计入抓取中心：`t_contact = t_seed + R[:,0] * depth`；depth 列置零，两份数组的行一一对应。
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
