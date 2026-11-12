# RH56F1 参考点选取

`pick_references.py` 是新增的交互选点工具。它只生成独立候选模板，不修改正式 `grasp_template.json`、宽度表、碰撞缓存，也不连接手或机械臂。
界面使用 anydex 环境的 Open3D；工具自动调用现有 mujoco 环境，计算局部点坐标、整手几何和两组姿态，无需手动切换环境。

## 启动

在桌面终端执行：

```bash
cd /home/jonas/Project/AnyDexGrasp
/home/jonas/miniconda3/envs/anydex/bin/python -B 1_own/rh56f1/pick_references.py
```

## 选点顺序

1. 第一个窗口选拇指（thumb），第二个窗口选食指（index）。橙色为当前可选指腹，灰色为整手背景，紫红色小球标记该指旧参考点。先旋转并放大，观察靠近指端、朝向夹持空间的实际指腹表面，避开尖端边缘及指背。
2. 鼠标左键拖动旋转，滚轮缩放；按住 **Shift + 鼠标左键**选一个橙色点。**Shift + 鼠标右键**撤销误选。
3. 每根手指只选一个点，按 **Q**关闭当前窗口进入下一步。如果误选灰色背景/紫色标记或选了多个点，工具提示并重新打开当前窗口；没有选点就关闭则取消本次操作，不生成候选模板。
4. 接着依次显示全张开（open）和食指控制值1500（index_1500）的新旧对比。关闭前一个窗口进入后一个。旧点：拇指紫红、食指青、中心白；新点：拇指红、食指黄、中心绿。新坐标系红/绿/蓝分别为接近轴X、闭合轴Y、第三轴Z。灰色线为旧参考连线，绿色线为新参考连线。
5. 检查新点是否仍在朝向夹持空间的指腹表面、中心是否位于两点中间、接近方向是否合理。工具会打印两组姿态的新旧宽度和中心移动量，以及1300–1740控制值范围内新宽度是否严格递增。

选点使用网格表面采样，点被精确记录为 **link局部坐标 + 所在三角面编号**，不会把窗口中的手坐标误当局部坐标。
“在网格上”和“宽度递增”并不能保证指腹相对、稳定抓取或桌面无碰撞，需要通过对比图确认所选位置。

## 输出与重新查看

关闭两组对比窗口后，保存到：

```text
1_own/rh56f1/reference_selection/grasp_template.proposed.json
```

其中保留原模板其他配置，更新两点、三角面编号和选点说明，附带旧点、源文件校验值、两组姿态对比及新宽度范围。
**它是待确认的候选配置，正式流程仍使用旧模板。** 如果宽度不严格递增，需重新选点，不应直接重建现有宽度表。

重新查看已保存结果（不重新选点、不写文件）：

```bash
/home/jonas/miniconda3/envs/anydex/bin/python -B 1_own/rh56f1/pick_references.py --review
```

重新选一版，保留上一版：

```bash
/home/jonas/miniconda3/envs/anydex/bin/python -B 1_own/rh56f1/pick_references.py \
  --output 1_own/rh56f1/reference_selection/grasp_template.v2.json
```

查看第二版时使用同一路径：

```bash
/home/jonas/miniconda3/envs/anydex/bin/python -B 1_own/rh56f1/pick_references.py \
  --output 1_own/rh56f1/reference_selection/grasp_template.v2.json --review
```

默认候选已存在时会拒绝覆盖。源正式模板若已改变，旧候选的对比检查会报错，避免将新旧版本混用。
在确认候选之前，不运行正式几何/宽度表重建指令；确认后再应用新点并更新相关数据。

## 无窗口测试

```bash
/home/jonas/miniconda3/envs/anydex/bin/python -B -m unittest discover \
  -s 1_own/rh56f1/tests -p 'test_*.py' -v
```
