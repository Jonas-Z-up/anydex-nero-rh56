# 观测位姿核对

直接运行（可在任意目录执行）：

```bash
/home/jonas/miniconda3/envs/mujoco/bin/python -B /home/jonas/Project/AnyDexGrasp/1_own/nero/observe/observe_pose.py
```

窗口显示 NERO、连接件和 RH56F1。机械臂七轴从零位开始，停留1.5秒，
用4秒平滑移动到 `[0, 0, 0, 60, 0, 0, 85]` 度，然后保持，关闭窗口结束。
鼠标左键旋转视角，右键平移，滚轮缩放。

手部固定为相机让位的观测控制值 `[1740,1740,1740,1740,1350,1800]`，
包括全部联动关节；这不代表已读取真机手指姿态。
采图后实际执行抓取时，程序先切换到 `[1740,1740,1740,1740,1350,900]`；
实时运行 `collect_rh56f1_grasp_data.py --once` 会自动使能、从各轴距目标不超过30°的位置归位，
并设置上述1800观测手型；采图推理后保持连接，等待终端输入 q 才退出。
不执行后续抓取/放置，不切换到900；无需启动 GUI。归位前须确认路径畅通，详见上级 README。
观测角度和手部安装角度统一读取 `1_own/config/nero_rh56f1.json`。
180° 已写入公共装配模型，程序校验该角度，不再运行时叠加旋转。

复用 `NERO&RH56F1/simulation/models/nero_rh56f1_alignment.xml`，
J7 的85°处于现有模型约±90°范围；这里直接设置关节位置并计算正运动学，
供核对模型零位、轴向及安装变换。
当前不施加额外关节偏置，也不进行动力学积分或碰撞阻挡。

无窗口校验：在上述命令末尾加 `--check`。

输出三个视角 PNG（从 AnyDexGrasp 根目录执行）：

```bash
MUJOCO_GL=egl /home/jonas/miniconda3/envs/mujoco/bin/python -B \
  1_own/nero/observe/observe_pose.py --render 1_own/nero/observe/images
```

图中的平面用于模型显示；实物桌高使用点云估计或配置中的实测值。
