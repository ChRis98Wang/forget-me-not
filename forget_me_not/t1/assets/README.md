# QYRO T1-V2

`t1.xml` 来自本机 `mjlab_ws/t1_foothold` 的 `assets/t1.xml`，提交
`fe32276629dfded464f572b5bbc183d0ffbc1d2e`，文件 SHA-256 为
`24dfd2f4b58d5e996e9332dcc5775d3de44b0d629bf0ab8f82481921da5aed39`。
原始模型为 [PrimebotTech T1-V2](https://github.com/PrimebotTech/primebot-t1-urdf/tree/3a3a8b1bb31233f9add4362ccb9389821e85d86c)
中的 XML 和 URDF。该版保留惯量、关节及接触几何，机身使用简化碰撞体，无 STL 依赖。
原模型的 [package.xml](https://github.com/PrimebotTech/primebot-t1-urdf/blob/3a3a8b1bb31233f9add4362ccb9389821e85d86c/package.xml#L11)
标注许可为 BSD，未指明具体版本。仿真配置尚未在实机上标定。

12 个位置执行器依次控制 FL、FR、RL、RR 的 HIP_ROLL、HIP_PITCH、KNEE。
PD 增益 80/4，力矩限幅 ±32 N·m，关节范围逐项读取 XML。
去除浮动基座后，零起始索引 9 和 13 为后轮，阻尼 0.5 N·m·s/rad，无驱动。
前足球体半径 22 mm，后轮半径 70 mm、全宽 30 mm。

`../gait.py` 将同一项目的 `t1/gait.py`、`t1/task.py` 中的对角时钟、
足端 IK 和动作缩放改为单环境 NumPy 函数，增加了速度过渡、静止与反向行进。
