# Forget-Me-Not: Long-horizon Visual Memory for Humanoid Control with Large-Scale Reinforcement Learning

This repository provides the implementation for the paper:

[Forget-Me-Not: Long-horizon Visual Memory for Humanoid Control with Large-Scale Reinforcement Learning](https://forget-me-not-rl.github.io/)\
Nico Bohlinger, Jan Peters, Carmelo Sferrazza

[Paper](https://arxiv.org/abs/2612.12774) / [Project page](https://forget-me-not-rl.github.io/)

## Q1 V3 · Isaac Lab 3.1

[离线技术报告 · 下载 HTML 后打开](Q1_LAB31.html) · [模型来源与 SHA-256](q1_core/SOURCES.md) · [配置工厂](q1_lab/config.py) · [策略与 PPO](q1_fmn/lab31.py)

本分支的 Q1 默认入口为 `python -m q1_lab`，直接使用 Isaac Lab v3.1.0 的 `ManagerBasedRLEnv`、Newton / MJWarp、Gymnasium 和批量 Torch。40 + 160 槽 Transformer-XL 视觉记忆、独立镜像 GRU 里程计和相对位姿偏置。踏石往返在回程屏蔽深度，高台以全身登台并站稳为目标。 全身 22 关节自由控制。相对指令给出速度或导航路线，落脚位置由双足策略选择。高台用 `--task climb` 或 `--task climb_down`。第 0 至 4 级高 0.10 至 0.50 m，均为仿真课程目标。只验证了台面、边缘和稳定时间判定，尚无策略自主登台证据。

### 安装和 CPU 核验

使用官方 [Isaac Lab v3.1.0](https://github.com/isaac-sim/IsaacLab/tree/ea68a5be7af4e4bc6d8f9d8d24f51c2a189af278) 的 Python 3.12 环境和 Newton 基础依赖。全新环境可在该版本的 IsaacLab 根目录执行 `uv sync --frozen`。已具备环境时直接激活。在本仓根目录运行以下命令，每次只加载一个仓库。厂商原始 XML 或已核验的无网格 XML 由用户按[来源说明](q1_core/SOURCES.md)放在外部。USD 在本机生成，缓存与训练输出请放在 Git 之外。

```bash
source /path/to/IsaacLab-3.1.0/.venv/bin/activate
export Q1_MODEL="$HOME/.local/share/qyro-q1-v3/q1_v3.xml"
python -m q1_lab list
CUDA_VISIBLE_DEVICES="" python -m q1_lab.verify --report /tmp/q1-fmn-verify.jsonl
CUDA_VISIBLE_DEVICES="" python -m q1_lab smoke --device cpu --task round_trip --num-envs 2 --steps 6 --level 1 --dr
CUDA_VISIBLE_DEVICES="" python -m unittest q1_lab.test_robot q1_lab.test_transitions q1_lab.test_odometry q1_lab.test_shadow q1_fmn.test_lab31
```

`verify` 默认用 48×32 两路 CPU 检查全部 16 个实际场景，含物理运动、接触子步、传感帧龄、部分重置和终止帧。训练和 smoke 默认深度为 288×190。官方环境已用 `python -m q1_lab.verify --width 288 --height 190` 逐项复测。CPU 已完成短更新、续训、评估及无窗口回放。当前没有 GPU 吞吐、收敛或真机性能数据。

### 选择任务与训练

下表任一任务名都可替换 `task`。以下单卡示例用于驱动及依赖满足 3.1 要求的独立训练机。按显存逐步调整并行数，当前提供单进程单设备训练。使用 `--device cpu` 可做小规模验证。训练默认启用 DR，`--level curriculum` 自动调级，整数固定难度。训练与评估使用不同场景种子空间，eval 与 play 共用留出集。

```bash
task=round_trip
out="$HOME/q1-runs/fmn-$task"
python -m q1_lab train --device cuda:0 --task "$task" --num-envs 8 --level curriculum --variants 2 --seed 19 --steps 32 --iterations 100 --out "$out"
python -m q1_lab train --device cuda:0 --resume "$out" --out "$out" --iterations 100
python -m q1_lab eval --device cpu --checkpoint "$out" --task "$task" --level 1 --seed 12033 --num-envs 2 --steps 3000 --trace "$out/evaluation.jsonl"
python -m q1_lab play --device cpu --checkpoint "$out" --task "$task" --level 1 --seed 12034 --steps 600 --headless
python -m q1_lab.shadow --device cpu --checkpoint "$out" --input /path/to/sensors.npz --out "$out/predictions.jsonl"
```

`play` 可用 `--render` 打开 Newton 可视化，本轮只测了 headless。训练输出 `latest.pt` 与 `metrics.jsonl`。同任务、种子、档位、布局数、DR、回合长度与并行数恢复课程窗口。恢复会启动新回合。新格式为 `q1-isaaclab-3.1-v1`，传感合同为 `q1-sensors-v1`。旧 MuJoCo 权重继续用下方原入口。评估可跨同族任务，须按目标任务选择控制映射。shadow 严格读取十个机载字段及可选 reset，输出动作和关节目标日志，禁止覆盖已有日志，无硬件写入。

| 任务名 | 场景 / 目标 | 级别 | Gym ID |
|---|---|---|---|
| `round_trip` | 踏石往返与遮挡倒退 | 0–3 | `Isaac-Q1-FMN-round-trip-v0` |
| `flat` | 平地行走与站稳 | 0–3 | `Isaac-Q1-FMN-flat-v0` |
| `start_stop` | 起步、途中停稳、再起步 | 0–3 | `Isaac-Q1-FMN-start-stop-v0` |
| `velocity` | 全向速度与转向跟踪 | 0–3 | `Isaac-Q1-FMN-velocity-v0` |
| `threshold` | 跨门槛 | 0–3 | `Isaac-Q1-FMN-threshold-v0` |
| `hurdles` | 连续矮障碍 | 0–3 | `Isaac-Q1-FMN-hurdles-v0` |
| `corridor` | 窄走廊通行 | 0–3 | `Isaac-Q1-FMN-corridor-v0` |
| `furniture` | 绕过家具与箱子 | 0–3 | `Isaac-Q1-FMN-furniture-v0` |
| `ramp` | 纵向斜坡 | 0–3 | `Isaac-Q1-FMN-ramp-v0` |
| `cross_slope` | 横坡通行 | 0–3 | `Isaac-Q1-FMN-cross-slope-v0` |
| `rough` | 连续起伏地面 | 0–3 | `Isaac-Q1-FMN-rough-v0` |
| `rubble` | 碎石路 | 0–3 | `Isaac-Q1-FMN-rubble-v0` |
| `stairs_up` | 上楼站稳 | 0–3 | `Isaac-Q1-FMN-stairs-up-v0` |
| `stairs_down` | 下楼站稳 | 0–3 | `Isaac-Q1-FMN-stairs-down-v0` |
| `climb` | 上独立高台后站稳 | 0–4 | `Isaac-Q1-FMN-climb-v0` |
| `climb_down` | 上台站稳后从另一侧下台 | 0–4 | `Isaac-Q1-FMN-climb-down-v0` |

### Gym 与传感器

先导入 `q1_lab` 完成注册。官方 `isaaclab_tasks.utils.parse_env_cfg` 能解析这些 ID。自定义任务种子、场景和相机请在创建配置时传入，确保碰撞几何和标签一致。策略训练使用本仓 CLI 和原有 PPO 网络。示例读取配置并启动原生 Gym 环境。

```python
import gymnasium as gym
import torch
from isaaclab.app import launch_simulation
from q1_lab import IDS, make_cfg

task = "round_trip"
cfg = make_cfg(task, device="cpu", num_envs=2, level=1, variants=1)
with launch_simulation(cfg, launcher_args={"device": "cpu", "device_explicit": True}):
    env = gym.make(IDS[task], cfg=cfg)
    try:
        obs, _ = env.reset()
        obs, reward, terminated, truncated, extras = env.step(torch.zeros(2, 22))
    finally:
        env.close()
```

控制 50 Hz，物理 500 Hz，ToF 10 Hz。Actor 只读 `obs["policy"]` 中的 IMU、q、dq、上次动作、相对指令、步态及带帧龄的光轴 Z 深度。默认安装位和内参是仿真假设。可传 `--camera camera.json` 设置 `width,height,fx,fy,cx,cy,offset,pitch,near,far`，角度单位 rad，长度单位 m。终止前观测见 `extras["final_obs"]`，训练专用标签及地形在 `obs["critic"]`。版本基线为 `74480d8436922886345df5099626fa47e6c366ab`。

## Q1 · 原 MuJoCo 对照入口


[安装、训练、评估与只读回放](q1_fmn/Q1.md) · [外部模型与来源](q1_core/SOURCES.md) · [双足步态、传感接口和随机化](q1_core/README.md)

[离线技术报告 · 下载后打开 HTML](Q1_TASKS.html) · [场景参数](q1_core/SCENES.md)

`python -m q1_fmn tasks` 列出 16 个 MuJoCo 任务。保留踏石往返和遮挡倒退，新增起停、全向控制、门槛、家具、坡道、双向楼梯和独立高台等课程。训练用 `--task climb` 选择上台站稳，用 `--task climb_down` 选择上台后下台。策略根据传感器和相对指令自主迈步。

CPU 已验证任务入口、反传、续训和只读回放。0.40 m 与 0.50 m 高台属于实验档，所有高度的自主攀爬能力均未验证。仓库不附模型或已训练策略。

## QYRO T1-V2 四足版

[T1 运行说明、训练与评测](T1.md) · [上游演示](https://github.com/amazon-far/forget-me-not/blob/b67573abc67d362c0c9d98946bd89760e75906ff/assets/teaser.gif)

T1 使用独立的 MuJoCo + PyTorch 入口。Linux 单卡训练从平地开始，按往返成功率逐级增加踏石难度。默认使用前向 ToF 窗口估算外参、10 Hz 深度、50 Hz 动作和 1.65 Hz 对角步态时钟。无需子模块、数据集或预训练权重。

```bash
git clone https://github.com/ChRis98Wang/forget-me-not.git
cd forget-me-not
./t1.sh install cu128
./t1.sh test
./t1.sh server
```

再次执行 `./t1.sh server` 自动从 `runs/t1_server/latest.pt` 续训。默认小模型，论文尺寸用 `./t1.sh server --profile paper --out runs/t1_paper`。CPU 预检、监控与评测见 [T1.md](T1.md)。下方安装与运行步骤供原版 G1 使用。

## Overview

Forget-Me-Not is an architecture that maintains a long-horizon visual memory for reinforcement learning policies, managing memory entries by their attention scores rather than first-in-first-out. This repository contains the JAX training and evaluation code for the Unitree G1 with a single depth camera across our three tasks, built on top of [holosoma](https://github.com/amazon-far/holosoma).

## Getting Started

```bash
git clone --recurse-submodules https://github.com/amazon-far/forget-me-not.git
cd forget-me-not
bash scripts/install.sh
source .venv/bin/activate
```

Train Forget-Me-Not on stepping stones without box, stepping stones with box, and motion tracking:

```bash
python experiments/run.py configs/stones/fgn.yaml --devices 8 --seed 42
python experiments/run.py configs/stones_box/fgn.yaml --devices 8 --seed 42
python experiments/run.py configs/tracking/fgn.yaml --devices 8 --seed 42
```

Here, `--devices` sets the number of GPUs and `--seed` sets the random seed. The motion tracking task loads reference motions from the directory specified by `HOLOSOMA_BONES_ROOT`, following the format documented in `forget_me_not/environments/jax/tracking/bones.py`. The Bones-SEED dataset is not included and has to be obtained separately under its own license.

The `configs/` directory also includes YAML files for all baselines and alternative memory backbones evaluated in the paper.

Checkpoints are saved to `logs/train/forget-me-not/<run>/model_<iteration>.pt`. To evaluate a checkpoint on the stepping stones tasks, run:

```bash
python experiments/eval.py CHECKPOINT --output eval.json
```

## Citation

```bibtex
@article{bohlinger2026forget,
  title={Forget-Me-Not: Long-horizon visual memory for humanoid control with large-scale reinforcement learning},
  author={Bohlinger, Nico and Peters, Jan and Sferrazza, Carmelo},
  journal={arXiv preprint arXiv:2612.12774},
  year={2026}
}
```

## License

This code is released under the Apache-2.0 license. See LICENSE for details.
