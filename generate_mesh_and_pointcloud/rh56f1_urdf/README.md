# RH56F1 前置准备与碰撞筛选

全部指令在 AnyDexGrasp 根目录执行。程序用于离线建模和筛选，不控制真机。

当前有三种抓型，各自一套模板、一张 1 mm 宽度表和一套 2 mm 碰撞缓存：

| 抓型 | 闭合指 | 宽（拇指→指组质心） | 预抓取 | 闭合 |
| --- | --- | --- | --- | --- |
| `thumb_index` | 食指 | 34–95 mm（62 档） | `[1740,1740,1740,1740,1350,900]` | `[1740,1740,1740,1100,1350,900]` |
| `tripod` | 食指+中指 | 32–95 mm（64 档） | `[1740,1740,1740,1740,1350,750]` | `[1740,1740,900,900,1350,750]` |
| `envelope` | 四指 | 27–87 mm（61 档） | `[1740,1740,1740,1740,1350,600]` | `[900,900,900,900,1350,600]` |

预抓取开口按物体宽度从表中选择；`close` 是到位后的夹紧目标，手指靠力限停住。
tripod 不参与的无名指、小指在所有姿态保持 1740（张开），与官方 Inspire 表的“未使用/张开”约定一致。

## 目录与执行顺序

| 入口 | 作用 | 执行时机 |
| --- | --- | --- |
| `0_check_mapping.py` | 控制值转换为模型关节角 | 修改控制映射后 |
| `1_pick_references.py` | 交互选择指腹参考点，保存独立提案 | 需要调整参考点时 |
| `2_build_width_table.py` | 生成 1 mm 档位的开口、抓取中心和坐标变换查表 | 修改映射、参考点、模型或档位后 |
| `3_export_geometry.py` | 导出整手网格/点云，或预览参考点 | 几何检查，可选 |
| `4_build_collision_cache.py` | 按候选生成所需姿态的 2 mm 碰撞缓存 | 新候选缺少缓存或来源变化时 |
| `5_demo_collisions.py` | 验证无碰撞、终点碰撞、仅路径碰撞 | 修改碰撞逻辑后，可选 |
| `6_filter_scene_collisions.py` | 检查真实场景候选及接近路径 | 每次处理场景时 |

- `core/`：可导入的实现模块；编号脚本调用这些模块。`core/templates.py` 定义抓型模板的校验与姿态读取。
- `config/`：正式控制映射与三份抓型模板。
- `generated/`：`width_lookup_<抓型>.json`、示例几何、`collision_cache/<抓型>/` 按版本保存的缓存。
- `results/`：参考点提案/备份、演示和场景检查结果。
- `tests/`：映射、几何、候选转换、碰撞及选点测试。

一个抓型名同时决定三处路径：`config/grasp_template_<抓型>.json`、
`generated/width_lookup_<抓型>.json`、`generated/collision_cache/<抓型>/`。
除控制映射和手模型外三者互不共享，缓存不会跨抓型误用。
只改某个抓型的模板时，仅该抓型的缓存失效。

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

所有编号脚本都接受 `--grasp-type {thumb_index,tripod,envelope}`，默认 `thumb_index`。

### 0–3：映射、参考点与宽度表

```bash
# 查看某个姿态的12个活动关节角。
python3 -B "$RH/0_check_mapping.py" --controls 1740 1740 1740 1740 1350 750

# 选点：依次为模板 closing_fingers 中的每根手指。Shift+左键选点，Shift+右键撤销，Q进入下一窗口。
"$AX" -B "$RH/1_pick_references.py" --template "$RH/config/grasp_template_tripod.json"

# 重建该抓型的1 mm宽度表（62–64档），再预览姿态与抓取坐标系。
"$MJ" -B "$RH/2_build_width_table.py" --grasp-type tripod
"$MJ" -B "$RH/3_export_geometry.py" --grasp-type tripod --preview
```

`1_pick_references.py` 要求在 `pregrasp` 姿态下选点；`thumb`、`index` 已人工选过，
`middle/ring/little` 使用“距 link 原点最近的表面点”自动值（实测 0.002 mm，与 index 的 0.40 mm 同量级）。
提案不会自动生效：确认后才替换 `config/grasp_template_<抓型>.json`，并重建宽度表和所需缓存。

预览中：拇指紫红、闭合指青色、其质心黄色、中心白；黄箭头为闭合线，RGB轴为 X接近/Y闭合/Z。
导出网格或点云时加 `--pose all`（默认）或不带 `--preview`。

### 4–6：缓存与碰撞筛选

缓存包含宽度表全部档位，以及“观察→预抓取”过渡路径的每个采样姿态和闭合姿态——
`nero/planning.py` 按精确六通道键查缓存，缺任一采样姿态都会拒绝执行。

```bash
"$MJ" -B "$RH/4_build_collision_cache.py" --grasp-type tripod --all-entries
"$AX" -B "$RH/5_demo_collisions.py" --grasp-type tripod
```

合成场景验证预期依次输出：`clear=False/False`、`final_collision=True/True`、
`approach_only=True/False`（分别为整条路径碰撞/终点碰撞）。结果位于 `results/collision_demo/`。

真实场景（先通过 `1_own/` 完成采图和推理）：

```bash
SCENE=1_own/data/scene_002
"$MJ" -B "$RH/4_build_collision_cache.py" --grasp-type tripod \
  --input-grasps "$SCENE/inference/grasps.npy" --opening-margin-mm 5
"$AX" -B "$RH/6_filter_scene_collisions.py" --grasp-type tripod \
  --scene "$SCENE/scene.npy" --grasps "$SCENE/inference/grasps.npy" \
  --opening-margin-mm 5 --max-hit-voxels 4 \
  --output "$RH/results/scene_checks/scene_002_tripod.json" --preview-index 0
```

灰色为场景，蓝色为接近起点，终点绿色表示通过，红色表示碰撞。
`--preview-index` 是输入候选的原始编号；输出的 `accepted_input_indices` 为通过编号。
推理、缓存和筛选的开口余量须一致：推理默认5 mm，缓存和筛选默认0，所以上例显式设为5。
筛选默认接近路径40 mm、步长2 mm；当前公共配置 `collision.max_hit_voxels=4`。
注意 2 mm 体素下同样重叠会产生约为 3 mm 时 2.9 倍的命中体素数，阈值不能沿用旧的 2。
移动手位姿不改变关节姿态，不需因此重建缓存。

## 数据约定与验证

六通道顺序：小指、无名指、中指、食指、拇指弯曲、拇指旋转，输入单位0.1°。
四指模型角为 `radians(174-control/10)`，拇指弯曲为 `radians(135-control/10)`，
拇指旋转为 `radians(180-control/10)`；其余关节递归使用 URDF mimic。
四指合法范围 900–1740：800 会同时超出 SDK 范围与 URDF 限位（87.6°），不能使用。

宽度定义为“拇指指腹参考点到闭合指指腹质心的距离”。两个以上闭合指时，质心取代单点，
所以三指与四指的宽度、闭合线、接近轴都随抓型改变：

- `thumb_index` 接近轴 = 掌心 +Z 在垂直于 Y 平面的投影（`approach_rule: hint_projection`，与旧结果一致）。
- `tripod/envelope` 接近轴 = 拇指与各闭合指参考点拟合平面的法向（`approach_rule: contact_plane`）。

抓取帧随宽度变化很大（thumb_index 在 1300→1740 之间 X 转 25.0°、中心移动 34 mm），
因此每档都必须存自己的 `T_hand_grasp`，不能用单一张开帧代替。
`T_scene_hand = T_scene_grasp @ T_grasp_hand`，位置单位为米。
宽度选择满足“候选宽度+余量”的最小档位；低于最小开口使用最小档，超过最大开口拒绝。
表宽低于约 1253（该控制下指腹参考点回折）不单调，故摆动下限取 1300。

Python 导入示例：

```python
from generate_mesh_and_pointcloud.rh56f1_urdf.core.convert_candidate import RH56F1Converter
converter = RH56F1Converter(grasp_type="tripod")
```

场景为同坐标系、米单位的 Nx3 点云；候选为 GraspNet Nx17 数组。
`1_own/` 的 `grasps.npy` 已将源深度计入抓取中心，勿重复叠加；`raw_grasps.npy` 保留源深度。
缓存对来源及内容校验，配置或实现变化后需重建；不要手动修改哈希目录或清单。
碰撞检查使用整手2 mm近似占用及可见点云，不包含手指闭合、机械臂碰撞或逆运动学。
旧的 3 mm / 441 档结果保存在 `generated/archive_3mm_441bins/`，仅供对照，不再参与校验。

```bash
"$MJ" -B -m unittest discover -s "$RH/tests" -p 'test_*.py' -v
"$AX" -B -m unittest discover -s 1_own/script/tests -p 'test_*.py' -v
```
