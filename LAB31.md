# T1 · Isaac Lab 3.1 与前向 ToF

`isaaclab-3.1` 分支使用 Isaac Lab 3.1 的无 Kit Newton MJWarp 求解器。训练循环保留原来的 Forget-Me-Not 视觉记忆、序列 PPO、步态时钟、课程、奖励及检查点格式。物理为 500 Hz，控制为 50 Hz，ToF 为 10 Hz。没有引入 RSL-RL、Isaac Sim、RTX 渲染或 OptiX 依赖。旧的 MJX-Warp 与原生 MuJoCo 命令仍可使用。

## FMN V3 玩具往返

在 `t1-toy-fmn` 分支按 [FMN V3 专用指南](TOY_FMN.md) 执行 `./t1.sh lab smoke toys-fmn` 和 `./t1.sh lab toys-fmn`。该入口有独立的课程、优化器和显存设置。下文中的 `isaaclab-3.1` 分支及普通 `lab toys` 命令用于旧基线。

## 在 Linux x86_64 上先验证一张卡

[Isaac Lab 3.1 官方安装要求](https://isaac-sim.github.io/IsaacLab/release/3.1.0/source/isaaclab/installation.html)为驱动 **595.58.03** 或以上。R580 仅作为实验路径。本分支按 [CUDA 13.0 GA 对应的 Linux 驱动](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-toolkit-release-notes/index.html) 将实验下限设为 **580.65.06**。这只能筛选候选主机，Warp JIT、CUDA Graph 和显存容量都要上机验证。低于下限请继续用已验证的 MJX-Warp 环境。

使用独立检出目录，保留正在训练的仓库和环境。需要系统 Python 3、支持 cu130 的 uv 和 NVIDIA GPU。安装脚本使用 uv 创建 Python 3.12 环境 `.venv-t1-lab31`，不改系统驱动。训练输出目录相对当前工作目录。

```bash
git clone --single-branch -b isaaclab-3.1 https://github.com/ChRis98Wang/forget-me-not.git forget-me-not-lab31
cd forget-me-not-lab31
./t1.sh lab doctor
# R580 实验安装。官方支持的驱动可省略 --experimental-580
./t1.sh lab install --experimental-580
nvidia-smi
read -rp '输入确认分配且空闲的 GPU 编号或 UUID ' GPU
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU"
./t1.sh lab smoke bridge  # 玩具五点改用 ./t1.sh lab smoke toys
```

短测和正式训练共用任务选择逻辑。`smoke bridge` 和 `smoke toys` 分别检查五点楼梯和五点玩具。速度版可用 `smoke stairs-velocity` 或 `smoke toys-velocity`。省略任务名时沿用玩具速度版。

`smoke` 先运行 `./t1.sh lab probe` 检查单卡、软件版本、Torch 反向传播和 Warp 互操作，随后在独立临时目录从头跑 4 环境 × 16 步 × 2 轮。脚本核对引擎、地形、指令、V25 输入输出尺寸、累计样本、有限 loss、零数值重置、相机帧、PPO 更新和非空检查点。五点版还要有航点命中统计，玩具版要有碰撞统计。两轮内没有命中或碰撞是允许的。通过时输出 `PASS T1 Lab`、任务、指令和临时目录。此检查只验证训练通路，无法判定策略效果或 1024 环境显存是否足够。

首轮会触发编译。若只有图捕获失败，可用 `./t1.sh lab smoke bridge --no-lab-graph` 定位问题，玩具换用 `toys`。该选项保留 GPU 求解器。默认 CUDA Graph 捕获 Newton 物理子步和接触统计，视觉与 PPO 仍用 Torch 执行。小批测试通过后再用独立目录做容量检查。

```bash
./t1.sh lab bridge --num-envs 128 --iterations 5 --fresh --out runs/lab31_check_bridge_128
# 测玩具时改用下一条
./t1.sh lab toys --num-envs 128 --iterations 5 --fresh --out runs/lab31_check_toys_128
```

## 正式训练

同一时刻每张卡只选一个任务。首次从随机权重启动，建议加 `--fresh` 防止误续训。恢复时去掉 `--fresh`，同一命令自动接续该输出目录的 `latest.pt`。

| 命令 | 指令和课程 | 默认输出目录 |
| --- | --- | --- |
| `./t1.sh lab toys-velocity` | 三维速度，玩具往返 | `runs/t1_lab31_toys-velocity` |
| `./t1.sh lab stairs-velocity` | 三维速度，连续上下楼往返 | `runs/t1_lab31_stairs-velocity` |
| `./t1.sh lab toys` | 五点，玩具往返 | `runs/t1_lab31_toys` |
| `./t1.sh lab bridge` | 五点，连续上下楼往返 | `runs/t1_lab31_bridge` |
| `./t1.sh lab stones` | 平地起步，逐级踏石 | `runs/t1_lab31_stones` |

默认 paper 网络，1024 环境，每轮 64 步，3 epochs × 8 minibatches，序列微批 32，packed 回放，目标 50,000 轮。用 `--until` 修改目标轮次或用 `--iterations` 指定本次追加轮数。玩具和楼梯沿用连续两个完整窗口达到 65% 的升级条件，玩具以零碰撞往返计成功。台阶最高 20 cm。

跨引擎、切换视觉扰动模式或迁移任务时用 `--init-from` 指向兼容的权重，并用 `--out` 选择新目录。迁移重置优化器、课程、轮次和视觉强度计数。`--resume` 仅用于同引擎、同视觉模式的续训。旧权重可走原来的推理和回放入口。历史中心采样权重的输入分布会发生变化，需要重新评测。原有五点网络不能直接转成速度网络。

```bash
# 与增强版保持相同种子和预算，单独测基础 V25 扰动
./t1.sh lab toys-velocity --lab-tof v25 --seed 42 --fresh --out runs/lab31_toys_v25
# 监控和原生 MuJoCo 评测可另开终端
export T1_PYTHON="$PWD/.venv-t1-lab31/bin/python"
./t1.sh eval --checkpoint runs/t1_lab31_toys-velocity/latest.pt --episodes 10 --vision-dr v25 --vision-steps 30000
./t1.sh monitor --logdir runs --port 6007
```

## EPA 溢出与存档恢复

[MuJoCo Warp 4.1.0](https://github.com/google-deepmind/mujoco_warp/blob/v4.1.0/mujoco_warp/_src/collision_convex.py#L1288-L1300) 为每个凸碰撞对分配 EPA 边界数组。其宽度和 `nconmax`、`njmax` 分别控制不同的容量。T1 在求解和 CUDA Graph 捕获时临时把该版本的宽度从 24 提高到 64，保留更大的上游设置，退出求解后恢复模块常量。此处用到了 MJWarp 的内部接口，未修改已安装文件。若上游更换分配方式，单环境故障处理仍生效。

每个控制步保留 10 个物理子步的标志。[EPA 超限时该碰撞对可能丢失接触](https://github.com/google-deepmind/mujoco_warp/blob/v4.1.0/mujoco_warp/_src/collision_gjk.py#L1475-L1532)。受影响的环境按现有数值故障规则结束回合，奖励为 −8，清空记忆并重新取帧，终止步的价值自举为零。该回合计入失败。其余环境继续运行。每轮 `epa_reset` 是 `numeric_reset` 的子集，监控器统计时只计一次。运行中的旧进程保持原逻辑。

- `numeric_faults.jsonl` 记录轮次、控制步、环境号、物理子步和标志位。步号及环境号从 0 开始。只达到求解器迭代次数上限不会触发重置。
- 1024 环境下，同一轮数值故障累计超过 10 次会停止采样。其他容量溢出或未知标志即使与 EPA 同时出现也会中止。此时先核对报错位和故障日志。
- 新训练在第 1 轮完成时写入 `latest.pt`，之后按原周期存档。采样阶段遇到运行时或浮点异常时，程序会尝试保存上一个完整更新。断电、进程强杀和 CUDA 上下文损坏仍可能丢失尚未存盘的进度。

若楼梯旧目录没有检查点，日志无法还原权重。保留旧目录，确认当前只暴露已分配的空闲卡，在新目录启动。

```bash
./t1.sh lab smoke bridge &&
  ./t1.sh lab bridge --fresh --until 50000 --out runs/t1_lab31_bridge_epa64
```

确认正式规模下超过第 10 轮并持续更新至第 20 轮以上，同时核查新目录的指标与检查点。再次启动时，若该目录已有 `latest.pt`，保留同一 `--out` 并去掉 `--fresh`。

## 从 288×190 到 72×42

相机使用光轴 Z 深度，单位米，固定水平 112°、垂直 82°，有效范围 0.25–6.0 m。代码形状按高、宽排列。相机标称位置沿用前窗估计，实机仍需核对外参。

1. 每个环境每 5 个控制步接收一帧。根据延迟在 7 个历史机身位姿中取样，加入该回合的外参扰动。Warp 仅追踪本次到帧的环境，每批至多 64 张原图。场景包含地面、踏石、楼梯和玩具箱体。暂未模拟机器人自遮挡。
2. `--lab-tof v25` 和 `--lab-tof enhanced` 在开启 `--vision-dr v25` 时都在整张 190×288 原图上模拟失真，然后执行相同的降采样。保留 V25 的 30% 轻扰动和 70% 重扰动，按每台机器人累计的 30,000 个控制步逐步加大重扰动，重置时采样。相机各轴平移 ±3 mm，滚转、俯仰、偏航分别 ±2°、±3°、±2°。轻、重两档的深度比例误差上限为 1% 和 2%，高斯噪声标准差上限为 30 和 50 mm，随 Z/6 缩放。随机丢点上限为 1.5% 和 3%，矩形空洞面积上限为 2% 和 4%。
3. 仅 `--lab-tof enhanced` 的重扰动叠加运动相关边缘混合、掠射角和低反射率丢点、局部深度偏差、最多 4% 的帧保持，以及受限的 ±20 ms 延迟抖动。轻档延迟 40–60 ms，重档满强度 40–120 ms，冻结会使图像内容更旧。附加项是压力测试近似，尚未用 T1 红外回波标定，不能视作真实相位和多径仿真。
4. 降采样将每行分成 72 个 4 列单元，纵向按像素中心分成 20 个 4 行单元和 22 个 5 行单元。每个原始像素恰好使用一次。平面上的逆深度随成像坐标线性变化，在每个单元内用有效相邻差分的中位数估计两个方向的斜率。先把深度对齐到单元中心，避免把平地的透视斜率当成障碍。
5. 对齐后，保留至少两个横向或纵向相邻的相近回波，取最近的一组。相邻误差容限为 18 mm 与较近 Z 的 2.5% 中的较大值。对距离该组中心 35 mm 或 4% 以内的点求均值，取较大半径。该组少于有效像素的 55% 时使用原始 Z 均值，防止把背景斜率强加到玩具。无可信回波时输出 6 m。
6. 训练和推理统一使用逆深度平面校正与受支持前景均值。Torch 的 `lab_tof.reduce_depth` 和 NumPy、JAX 的 `tof_reduce.reduce_depth` 共享单元边界和像素偏移。关闭视觉扰动仍然采用完整分辨率降采样。CNN 仍接收单通道 42×72，按 `(Z - 3.125) / 2.875` 归一化。法向、材质和干净深度不进策略。真机用 `T1Controller.from_checkpoint` 加载，传原始 190×288 米制 Z 和实际采集时间戳。先将传感器的特殊错误码置零。真机不会二次注入噪声。若外部已经生成 42×72，控制器将直接使用，请使用同一算法生成。

## 可复现的降采样对照

```bash
./t1.sh lab bench --seed 82371 --scenes 96 --json /tmp/tof_t1.json
```

中心采样只保留在离线对照工具中。每种地形各 96 个独立合成场景，六种算法共享同一批光线、噪声和空洞。下表来自带噪组。深度误差是有效点的平均绝对误差，单位 mm。玩具检出要求在有真值前景的对应单元内，至少一个预测高于地面 15 mm 且误差不超过 30 mm 加真值深度的 1%。外扩统计目标周围一圈及混合单元内被误标为前景的背景像素比例。

| 方法 | 平地误差 | 平地误报 | 台阶误差 | 踏石误差 | 玩具误差 | 玩具检出 | 玩具边缘外扩 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 历史中心采样 | 12.05 | 0.232% | 38.03 | 76.15 | 61.24 | 58/96 | 3.09% |
| 有效双线性 | 7.50 | 0.489% | 38.97 | 71.08 | 57.57 | 53/96 | 3.34% |
| 有效均值 | 8.42 | 0.155% | 43.34 | 83.19 | 62.71 | 38/96 | 3.63% |
| 最近深度 | 67.19 | 63.159% | 49.93 | 29.54 | 35.16 | 81/96 | 90.25% |
| 有效中值 | 8.87 | 0.059% | 30.70 | 67.36 | 58.05 | 54/96 | 3.47% |
| **统一降采样** | **5.65** | **0.054%** | **26.86** | **21.22** | **24.24** | **77/96** | **9.43%** |

选择这套降采样方法是为了兼顾测距和小目标可见性。与中心采样相比，台阶外扩从 9.35% 升至 18.74%，踏石从 8.10% 升至 16.14%。窄踏面评测要同时检查落足偏差、踩空和玩具接触。脚本采用独立的合成噪声分布，不含时序延迟，也没有跑策略。结果只衡量空间降采样，不代表任务成功率或真机精度。整幅渲染的吞吐和显存需要实卡比较。
