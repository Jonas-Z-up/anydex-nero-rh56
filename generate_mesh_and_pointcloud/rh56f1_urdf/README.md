# RH56F1 控制值 → 模型关节角（第一版）

入口：`generate_mesh_and_pointcloud/rh56f1_urdf/rh56f1_kinematics.py`。仅使用 Python 标准库，离线计算并输出 JSON；不会连接手、下发指令或自动写入文件。

## 使用

在 AnyDexGrasp 根目录运行，全张开二指预姿态：

```bash
python3 -B generate_mesh_and_pointcloud/rh56f1_urdf/rh56f1_kinematics.py --controls 1740 1740 1740 1740 1350 900
```

食指150°、其余姿态保持相同：

```bash
python3 -B generate_mesh_and_pointcloud/rh56f1_urdf/rh56f1_kinematics.py --controls 1740 1740 1740 1500 1350 900
```

转换已经读取的实际反馈（不执行新的读取）：

```bash
python3 -B generate_mesh_and_pointcloud/rh56f1_urdf/rh56f1_kinematics.py --feedback --controls 1742 1742 1742 1744 1350 900
```

输入顺序：小指、无名指、中指、食指、拇指弯曲、拇指旋转；单位0.1°。输出 `active_joint_angles_rad` 是六个独立关节，`joint_angles_rad` 是 URDF 中全部十二个活动关节，`joint_angles_deg` 仅供阅读。以关节名称关联，不依赖 PyBullet/MuJoCo 的数字索引。固定关节不输出。

参数含义：`python3 -B` 运行 Python 且不生成字节码缓存；`--controls` 提供完整六通道姿态；`--feedback` 处理已经读到的反馈值，不会自行读取真机；验证命令中的 `unittest discover` 查找并运行指定测试文件。

Python 调用：在可导入此模块的位置使用 `RH56F1Kinematics().control_to_joint_angles(controls)`，返回 `MappingResult`，其 `joint_angles_rad` 可供后续运动学/几何生成使用。默认从同级项目 `NERO&RH56F1/RH56F1_SDK` 读取右手 URDF；目录布局不同时，使用 `--urdf` 或构造函数传入模型路径。`--mapping` 可指定替代的映射配置。

## 第一版映射与依据

设输入除以10后的控制角为 θ，模型角单位为弧度：

| 通道 | 模型独立关节 | 初始换算 |
| --- | --- | --- |
| 小指、无名指、中指、食指 | `right_*_1_joint` | q = radians(174 − θ) |
| 拇指弯曲 | `right_thumb_2_joint` | q = radians(135 − θ) |
| 拇指旋转 | `right_thumb_1_joint` | q = radians(180 − θ) |

这些是**以合法全张开端点为弯曲零位的初始约定**，不是已经验证的 CAD 绝对零位标定。用户已确认全张开和食指1500的 MuJoCo 显示符合预期姿态与运动方向；尚未做精确的模型表面间距标定。`control_mapping.json` 中的 `zero_control`、`direction` 和 `joint_offset_rad` 保留了后续修正入口，关系为 `q = radians(direction × (control − zero_control) / 10) + joint_offset_rad`。

输入范围来自厂家 SDK `demo_serial.py`、用户手册2.5.11节及 `RH56F1角度资料.xlsx` 的“角度范围”工作表。`right_thumb_1_joint` 对应侧摆，`right_thumb_2_joint` 对应弯曲，不能按六通道输入顺序直接排列 URDF 关节。

所有联动从原 URDF 的 `mimic` 递归读取：四指远端为近端×1.1545；拇指第三关节为第二关节×1.2953，第四关节为第三关节×0.8962。第四关节不是直接取第二关节×0.8962。如 FK 引擎不自动执行 mimic，需要显式设置输出的全部十二个关节角。

厂家 Excel 的“四指角度关系”“拇指弯曲关系”提供非线性几何夹角关系；当前 URDF 使用固定联动比例。第一版保留 URDF 联动，不将 Excel 非线性曲线与模型 mimic 混用，也不将 SDK 控制范围强行缩放到 URDF 关节极限。控制量174°并不意味着 URDF 转角174°；URDF 约87.58°的上限也不意味着应把84°的控制变化拉伸到87.58°。

## 已有姿态对应结果

拇指弯曲1350、旋转900时，模型拇指弯曲为0°、旋转为90°；小指、无名指、中指1740时对应各自两关节均为0°。

| 食指控制值 | 食指近端模型角 | 食指远端模型角 | 已有实测距离约值（非模型预测） |
| --- | --- | --- | --- |
| 1740 | 0° | 0° | 100 mm |
| 1700 | 4° | 4.618° | 90 mm |
| 1650 | 9° | 10.3905° | 82 mm |
| 1600 | 14° | 16.163° | 75 mm |
| 1500 | 24° | 27.708° | 60 mm |
| 1400 | 34° | 39.253° | 45 mm |
| 1300 | 44° | 50.798° | 25 mm |

这些宽度仅作后续模型检查参考；本模块不生成宽度表、接触点、参考坐标系或碰撞几何，也没有用七个距离反求零位。

目标值越界直接报错；`-1` 代表“不更新目标”，无法确定几何姿态，必须提供实际角度或完整目标。显式 `--feedback` 模式允许端点外0.5°以内的反馈并截到合法端点，同时保留原始值并在 `feedback_adjustments` 报告处理结果；这是用于显示张开姿态的近似，不代表反馈值已被精确标定。更大的越界仍报错。输出始终检查 URDF 关节限位。

## 验证

```bash
python3 -B -m unittest discover -s generate_mesh_and_pointcloud/tests -p 'test_rh56f1_kinematics.py' -v
```

覆盖全张开、七个实测姿态对应的食指转角、各通道范围端点、嵌套联动、错误单位/不完整姿态/非有限数值、反馈端点处理。姿态与运动方向已由用户通过两组 MuJoCo 预览确认；后续检查见下方参考点预览。本阶段不宣称已完成真机几何标定。

## MuJoCo 姿态对照

在 AnyDexGrasp 根目录、桌面终端运行以下指令。使用现有 MuJoCo 环境和模型，不连接真机；只计算运动学，不运行动力学或力控。关闭第一组预览窗口后显示第二组。

```bash
/home/jonas/miniconda3/envs/mujoco/bin/python -B - <<'PY'
import time
import mujoco
import mujoco.viewer
from generate_mesh_and_pointcloud.rh56f1_urdf.rh56f1_kinematics import RH56F1Kinematics

model = mujoco.MjModel.from_xml_path('/home/jonas/Project/NERO&RH56F1/simulation/models/rh56f1_right_kinematic.xml')
data = mujoco.MjData(model)
mapper = RH56F1Kinematics()
for index in (1740, 1500):
    pose = mapper.control_to_joint_angles([1740, 1740, 1740, index, 1350, 900])
    for name, angle in pose.joint_angles_rad.items():
        data.qpos[model.jnt_qposadr[model.joint(name).id]] = angle
    mujoco.mj_forward(model, data)
    print(f'食指控制值 {index}；关闭窗口继续下一姿态。', flush=True)
    with mujoco.viewer.launch_passive(model, data) as viewer:
        with viewer.lock():
            viewer.cam.lookat[:] = [0.03, 0, 0.13]
            viewer.cam.distance = 0.45
            viewer.cam.azimuth = 135
            viewer.cam.elevation = -15
            viewer.opt.geomgroup[1] = 0
        while viewer.is_running():
            viewer.sync()
            time.sleep(0.02)
PY
```

检查对象：第一组中拇指与食指是否接近真机已确认的全张开相对姿态；第二组是否只有食指弯曲并向拇指靠近。已有真机指尖距离约100 mm和60 mm仅作参考；这段预览仅显示姿态，不显示下方新定义的表面参考点，不能把关节/物体坐标原点距离当作指尖间距。发现差异时记录哪个姿态、哪根手指、偏移方向，再修正初始映射；数值测试通过不等于物理标定完成。

## 二指抓型、参考坐标系与几何样例

`grasp_template.json` 定义一个 `Thumb_Index` 抓型和两组已有姿态；`generate_geometry.py` 生成整手网格、表面点云、3 mm体素碰撞点云及抓取坐标变换。程序只读取厂家 URDF、STL 和已有 MuJoCo 模型，不连接真机。

参考点首先取在两个 `force_sensor` 指腹网格表面：在各自局部 XY 包围盒中心沿 +Z 找最外层交点，局部点固定后随手指运动。这是供确认的初版接触参考位置，不表示已知物体接触点。使用局部坐标和所属三角面记录，避免把 link 原点误当指腹表面。

坐标约定与原项目的候选转换一致：

- 原点：两个参考点的中点。
- Y轴：由食指参考点指向拇指参考点，表示规划中的主闭合方向；不是关节转轴，也不是两条弯曲轨迹的交点。
- X轴：手基座 +Z 在垂直于 Y 的平面上的投影，指向远离手腕的接近方向；这是初始接近方向约定。
- Z轴：X × Y，构成右手坐标系。
- `T_hand_grasp` 将抓取系坐标转换到 `base_link`；手放入场景时使用 `T_world_hand = T_world_grasp @ T_grasp_hand`。

源网格和点云始终保存在 `base_link` 坐标系，不套用 Inspire 的手腕偏置。输出保留掌部和全部五指；厂家 `*_tip` 与 `*_force_sensor` 存在几乎重合的几何，选择后者保留一次。

在项目根目录生成样例：

```bash
/home/jonas/miniconda3/envs/mujoco/bin/python -B generate_mesh_and_pointcloud/rh56f1_urdf/generate_geometry.py
```

输出位于本目录 `meshes/`：

| 文件 | 作用 |
| --- | --- |
| `grasp_frames.json` | 每组控制值、12关节角、参考点、抓取坐标变换、文件路径和点数 |
| `source/Thumb_Index/{open,index_1500}.STL` | `base_link` 系中的整手三角网格 |
| `surface_pointclouds/Thumb_Index/{open,index_1500}.ply` | 面积加权采样的表面点云及法向量 |
| `source_pointclouds/voxel_size_3/Thumb_Index/{open,index_1500}.ply` | 参考原生成器，沿表面法向内移0至10.5 mm并体素降采样的碰撞点云 |

厚化点云沿用原程序的近似思路，不保证严格填满所有实体内部。当前按姿态命名，尚未作为生产用宽度查表接入候选转换或碰撞检测器。

只预览参考点和坐标轴（不重新写入生成文件）：

```bash
/home/jonas/miniconda3/envs/mujoco/bin/python -B generate_mesh_and_pointcloud/rh56f1_urdf/generate_geometry.py --preview
```

关闭第一个窗口后显示第二组；可拖动视角检查指腹。紫红球为拇指参考点，青球为食指参考点，白球为中心；红/绿/蓝箭头分别为 X/Y/Z，黄色箭头连接食指与拇指参考点。

现有模型参考点间距为：全张开约92.50 mm，食指1500约65.86 mm。用户测量的100/60 mm是指尖距离，两者取点不同，不能直接混作同一宽度，也未据此拟合控制值到模型角度的映射。用户已确认两组参考点和坐标轴预览符合描述，现已基于这些参考点构建下方离线宽度查表和候选转换。

验证全部现有映射和几何测试：

```bash
/home/jonas/miniconda3/envs/mujoco/bin/python -B -m unittest discover -s generate_mesh_and_pointcloud/tests -p 'test_rh56f1_*.py' -v
```

几何测试检查表面参考点、坐标系正交性、场景放置变换方向、食指闭合趋势和整手几何保留。

## 初版宽度查表与候选转换

新增文件：

| 文件 | 作用 |
| --- | --- |
| `build_width_table.py` | 对食指1300～1740的441个整数控制值逐档计算模型参考点和抓取系 |
| `width_lookup.json` | 离线查表结果，包括每档控制值、12关节角和抓取变换 |
| `convert_candidate.py` | 输入二指候选宽度、位置和姿态，输出 RH56F1 `base_link` 位姿和预抓取控制值 |

当前预抓取表固定拇指弯曲1350、旋转900及其余三指1740，只改变食指；不定义后续二指同时闭合的轨迹或力阈值。441档是控制值离散，不表示新增了441次实测。

当前仅使用 `model_reference`：以已确认的两个模型指腹参考点间距选姿态，保持候选宽度与模型几何一致，表内约45.05～92.50 mm。用户已移除真机指尖测量查询分支；上文历史测距只用于背景记录，不参与查表。

选择“满足候选宽度 + 开口余量的最小档位”，不插值旋转矩阵。小于表内最小值的请求使用最小开口，并报告 `uses_minimum_opening=true`；超过最大开口报错。默认余量为0，用户可显式指定总开口余量。没有沿用原碰撞检测脚本隐式乘1.7的处理。

重建查表（目前已生成，修改映射、模型或参考点后才需重建）：

```bash
/home/jonas/miniconda3/envs/mujoco/bin/python -B generate_mesh_and_pointcloud/rh56f1_urdf/build_width_table.py
```

离线转换一个60 mm候选，候选中心设为场景中的 `[0.4, 0, 0.3]` m、旋转为单位矩阵：

```bash
/home/jonas/miniconda3/envs/anydex/bin/python -B generate_mesh_and_pointcloud/rh56f1_urdf/convert_candidate.py --width-mm 60 --translation 0.4 0 0.3
```

预期 `controls=[1740,1740,1740,1449,1350,900]`，`model_reference_width_m≈0.060031`。`T_scene_hand` 为同一场景系中的手基座变换；它满足 `T_scene_hand @ T_hand_grasp = T_scene_grasp`。

指定 `--opening-margin-mm 5` 可额外张开总计5 mm；`--rotation` 接受按行排列的9个旋转矩阵数值（列向量为 X接近/Y闭合/Z）。`--approach-offset-mm` 单独指定沿候选 +X 的额外位移，默认0。

Python 中可直接使用：

```python
from generate_mesh_and_pointcloud.rh56f1_urdf.convert_candidate import RH56F1Converter

converter = RH56F1Converter()
result = converter.from_grasp(grasp)  # graspnetAPI.Grasp 对象
batch = converter.from_numpy(grasp_group.grasp_group_array)  # Nx17数组
```

批量转换返回 `converted` 与 `rejected`，都保留原 `input_index`；拒绝项带原因，避免过滤后错配原候选。候选的原始 `depth` 保存在 `source_depth_m`，不自动再沿 X 加一次；额外位移仅由 `approach_offset_m` 控制。

命令行批量输入为 `--input-grasps /path/to/candidates.npy`，输出JSON到终端，不连接任何硬件。生成查表需要 MuJoCo 环境，使用查表转换只需要 NumPy，因此已可在现有 anydex 环境中使用。

当前已完成离线选开口、候选坐标转换、GraspNet 数据接口，以及下方按需缓存和场景碰撞筛选。原 `robot_inspire.py` 和 `utils/collision_detector.py` 保留为 Inspire 流程；RH56F1 使用下方独立入口。输出仍是候选所在相机/场景坐标系中的手基座位姿，后续需要场景到机器人及手基座到 NERO 法兰的标定变换。

## 离线碰撞缓存与场景筛选

新增文件和输出：

| 文件/目录 | 作用 |
| --- | --- |
| `build_collision_cache.py` | 在 MuJoCo 环境中，按输入候选实际用到的档位生成整手厚化碰撞点云和占用体素；重复请求直接复用 |
| `collision_cache.py` | 读取缓存，核对查表、模型、网格及生成程序的文件指纹，拒绝过期、缺失或损坏的缓存 |
| `filter_collisions.py` | 转换 GraspNet 候选，将场景点变换到手坐标系，检查预抓取终点与直线接近路径，并输出保留/剔除的原始候选编号 |
| `demo_collisions.py` | 生成可复现的无碰撞、终点碰撞、仅接近路径碰撞三种场景并验证预期结果 |
| `../tests/test_rh56f1_collision.py` | 检查碰撞判定、旋转平移、路径中间碰撞、点密度、原编号及缓存失效行为 |
| `collision_cache/manifest.json` | 当前缓存的来源指纹、档位和文件索引 |
| `collision_cache/<指纹>/index_*.npz` | 每档的手坐标系点云、占用体素、尺寸和控制值；筛选程序读取 |
| `collision_cache/<指纹>/index_*.ply` | 同一档点云的可视化文件 |
| `collision_demo/` | 合成场景、候选数组、逐场景结果和 `summary.json` 汇总 |

第一版使用3 mm网格记录厚化点云占用；默认直线接近40 mm，每步不超过2 mm，包含起点和终点，期间关节保持对应预抓取姿态。碰撞计数是“被场景命中的不同手部体素数”，重复同一点不增加计数；默认 `--max-hit-voxels 0`，命中任意体素即剔除。

首先生成60 mm候选用到的档位（1449），再运行三种场景演示；都在 AnyDexGrasp 根目录执行：

```bash
/home/jonas/miniconda3/envs/mujoco/bin/python -B generate_mesh_and_pointcloud/rh56f1_urdf/build_collision_cache.py --width-mm 60

/home/jonas/miniconda3/envs/anydex/bin/python -B generate_mesh_and_pointcloud/rh56f1_urdf/demo_collisions.py
```

预期：

```text
clear: collision=False, final_collision=False, accepted=[0]
final_collision: collision=True, final_collision=True, accepted=[]
approach_only: collision=True, final_collision=False, accepted=[]
```

第二次生成相同缓存应输出 `Reused: index_1449`。文件指纹变化会生成新版本，运行筛选时发现已有缓存过期则报错，避免继续使用错误几何。仅生成请求档位，不预先生成全部441档。若改变映射/参考点，应先重建宽度表，再重建对应缓存。

单独筛选演示中的“仅路径碰撞”场景：

```bash
/home/jonas/miniconda3/envs/anydex/bin/python -B generate_mesh_and_pointcloud/rh56f1_urdf/filter_collisions.py \
  --scene generate_mesh_and_pointcloud/rh56f1_urdf/collision_demo/scene_approach_only.npy \
  --grasps generate_mesh_and_pointcloud/rh56f1_urdf/collision_demo/grasps.npy \
  --output generate_mesh_and_pointcloud/rh56f1_urdf/collision_demo/checked_approach.json
```

预期 `Accepted: 0; collision: 1; conversion rejected: 0`，结果中 `path_only_collision=true`。在桌面终端给上述命令添加 `--preview-index 0` 可打开 Open3D 预览：灰色是场景，蓝色是接近起点，终点整手按整条路径判定标红或标绿。路径碰撞时即使终点本身无碰撞，终点也标红。

真实离线数据的输入约定：

- 场景为非空 Nx3 数组，`.npy` 或 `.npz` 中名为 `points` 的数组；也支持 Open3D 可读的 `.ply`/`.pcd`。坐标单位必须是米，NaN/Inf会报错，不自动删除或换单位。
- 候选为 Nx17 GraspNet `.npy`，顺序为 `[score,width,height,depth,rotation(9),translation(3),object_id]`，宽度/位置单位为米，旋转矩阵列向量为 X接近/Y闭合/Z。
- 场景和候选必须已在同一相机/场景坐标系。点云应包含目标及周围障碍；程序不按物体标签自动剔除目标，也不判断空抓。

准备实际候选缓存及筛选的命令模板（将路径替换成已有数据）：

```bash
/home/jonas/miniconda3/envs/mujoco/bin/python -B generate_mesh_and_pointcloud/rh56f1_urdf/build_collision_cache.py \
  --input-grasps /path/to/grasps.npy --opening-margin-mm 5

/home/jonas/miniconda3/envs/anydex/bin/python -B generate_mesh_and_pointcloud/rh56f1_urdf/filter_collisions.py \
  --scene /path/to/scene.ply --grasps /path/to/grasps.npy \
  --opening-margin-mm 5 --output /path/to/collision_result.json
```

两步的开口余量必须相同；否则筛选可能选中未缓存的档位并报错。生成端也可指定 `--index-controls 1449 1500`；筛选端可用 `--approach-mm`、`--path-step-mm` 和 `--max-hit-voxels` 调整参数。原始 `depth` 仍仅作元数据，额外沿 +X 位移需显式指定 `--approach-offset-mm`，防止重复叠加。

Python 接口：

```python
from generate_mesh_and_pointcloud.rh56f1_urdf.collision_cache import CollisionCache
from generate_mesh_and_pointcloud.rh56f1_urdf.filter_collisions import RH56F1CollisionFilter

detector = RH56F1CollisionFilter(CollisionCache())
result = detector.filter_numpy(scene_points, grasp_group.grasp_group_array)
# result['accepted_input_indices'] 可用于索引原始候选和对应网络特征。
```

JSON同时保存 `collision_input_indices`、`conversion_rejected` 及逐候选的命中体素数和首次碰撞位置。未生成对应缓存时直接报错，不把缺失几何视作无碰撞。

该检查基于已观测点云和采样厚化几何，属于近似离散筛选；不保证完全填满实体或覆盖遮挡区域。当前检查预抓取及直线接近，不包含手指闭合、自碰撞、NERO手臂几何或逆运动学，筛选通过不等于已完成整机运动验证。
