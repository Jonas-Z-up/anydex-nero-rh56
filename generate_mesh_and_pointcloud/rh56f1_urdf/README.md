# RH56F1 前置准备与碰撞筛选

全部指令在 AnyDexGrasp 根目录执行。程序用于离线建模和筛选，不控制真机。
当前已有一种 `Thumb_Index` 抓型，参考点已更新；无需每次从0重新执行。

## 目录与执行顺序

| 入口 | 作用 | 执行时机 |
| --- | --- | --- |
| `0_check_mapping.py` | 控制值转换为模型关节角 | 修改控制映射后 |
| `1_pick_references.py` | 交互选择指腹参考点，保存独立提案 | 需要调整参考点时 |
| `2_build_width_table.py` | 生成开口、抓取中心和坐标变换查表 | 修改映射、参考点或模型后 |
| `3_export_geometry.py` | 导出整手网格/点云，或预览参考点 | 几何检查，可选 |
| `4_build_collision_cache.py` | 按候选生成所需姿态的碰撞缓存 | 新候选缺少缓存或来源变化时 |
| `5_demo_collisions.py` | 验证无碰撞、终点碰撞、仅路径碰撞 | 修改碰撞逻辑后，可选 |
| `6_filter_scene_collisions.py` | 检查真实场景候选及接近路径 | 每次处理场景时 |

- `core/`：可导入的实现模块；编号脚本调用这些模块。
- `config/`：正式控制映射、抓型及参考点配置。
- `generated/`：宽度表、示例几何、按版本保存的碰撞缓存。
- `results/`：参考点提案/备份、演示和场景检查结果。
- `tests/`：映射、几何、候选转换、碰撞及选点测试。

原始 URDF/STL 和 MuJoCo 模型继续引用同级项目 `NERO&RH56F1/`。
相机采集、网络推理及原始场景保留在 [`1_own/`](../../1_own/README.md)。

## 操作指令

先设置本终端使用的路径（新终端需要重新设置）：

```bash
cd /home/jonas/Project/AnyDexGrasp
RH=generate_mesh_and_pointcloud/rh56f1_urdf
MJ=/home/jonas/miniconda3/envs/mujoco/bin/python
AX=/home/jonas/miniconda3/envs/anydex/bin/python
```

### 0–3：映射、参考点与宽度表

```bash
# 查看全张开姿态的12个活动关节角；将第四个值改为1500可检查食指弯曲。
python3 -B "$RH/0_check_mapping.py" --controls 1740 1740 1740 1740 1350 900

# 选点：先拇指、后食指。Shift+左键选点，Shift+右键撤销，Q进入下一窗口。
"$AX" -B "$RH/1_pick_references.py"

# 正式参考点更新后，重建441档宽度表，再预览两组姿态。
"$MJ" -B "$RH/2_build_width_table.py"
"$MJ" -B "$RH/3_export_geometry.py" --preview

# 可选：导出整手网格和点云到 generated/meshes/。
"$MJ" -B "$RH/3_export_geometry.py"
```

选点提案默认保存为 `results/reference_selection/grasp_template.proposed.json`，存在时拒绝覆盖。
用 `--output 新路径` 保留另一版；加 `--review` 仅查看该提案。
**提案不会自动生效：确认后才替换 `config/grasp_template.json`，并重建宽度表和所需缓存。**
已应用的旧提案如需回看，应使用 `--template` 指定与其源哈希匹配的更新前备份。

预览中：拇指点紫红、食指点青、中心白；X/Y/Z轴为红/绿/蓝。
选点对比窗口的新点为拇指红、食指黄、中心绿。

### 4–6：缓存与碰撞筛选

合成场景验证：

```bash
"$MJ" -B "$RH/4_build_collision_cache.py" --width-mm 60
"$AX" -B "$RH/5_demo_collisions.py"
```

预期依次输出：`clear=False/False`、`final_collision=True/True`、
`approach_only=True/False`（分别为整条路径碰撞/终点碰撞）。结果位于 `results/collision_demo/`。

真实场景（先通过 `1_own/` 完成采图和推理，修改 SCENE 为实际目录）：

```bash
SCENE=1_own/data/scene_002
"$MJ" -B "$RH/4_build_collision_cache.py" \
  --input-grasps "$SCENE/inference/grasps.npy" --opening-margin-mm 5
"$AX" -B "$RH/6_filter_scene_collisions.py" \
  --scene "$SCENE/scene.npy" --grasps "$SCENE/inference/grasps.npy" \
  --opening-margin-mm 5 --output "$RH/results/scene_checks/scene_002.json" \
  --preview-index 0
```

灰色为场景，蓝色为接近起点，终点绿色表示通过，红色表示碰撞。
`--preview-index` 是输入候选的原始编号；输出的 `accepted_input_indices` 为通过编号。
推理、缓存和筛选的开口余量须一致：推理默认5 mm，缓存和筛选默认0，所以上例显式设为5。
筛选默认接近路径40 mm、步长2 mm、允许命中体素数0、最终位姿偏移0。
当前场景如需复查回退15 mm的效果，显式加 `--approach-offset-mm -15`；该参数并非通用配置。
移动手位姿不改变关节姿态，不需因此重建缓存。

## 数据约定与验证

六通道顺序：小指、无名指、中指、食指、拇指弯曲、拇指旋转，输入单位0.1°。
四指模型角为 `radians(174-control/10)`，拇指弯曲为 `radians(135-control/10)`，
拇指旋转为 `radians(180-control/10)`；其余关节递归使用 URDF mimic。
目前固定其余三指1740、拇指1350/900，仅对食指1300–1740建表。
当前模型参考点开口约33.61–95.90 mm，不使用历史真机指尖测距拟合。

抓取中心是两参考点中点；Y由食指指向拇指，X为手基座+Z在垂直于Y平面的投影，Z=X×Y。
`T_scene_hand = T_scene_grasp @ T_grasp_hand`，位置单位为米。
宽度选择满足“候选宽度+余量”的最小档位；低于最小开口使用最小档，超过最大开口拒绝。

Python 导入示例：

```python
from generate_mesh_and_pointcloud.rh56f1_urdf.core.convert_candidate import RH56F1Converter
```

场景为同坐标系、米单位的 Nx3 点云；候选为 GraspNet Nx17 数组。
`1_own/` 的 `grasps.npy` 已将源深度计入抓取中心，勿重复叠加；`raw_grasps.npy` 保留源深度。
缓存对来源及内容校验，配置或实现变化后需重建；不要手动修改哈希目录或清单。
碰撞检查使用整手3 mm近似占用及可见点云，不包含手指闭合、机械臂碰撞或逆运动学。

```bash
"$MJ" -B -m unittest discover -s "$RH/tests" -p 'test_*.py' -v
"$AX" -B -m unittest discover -s 1_own/script/tests -p 'test_*.py' -v
```
