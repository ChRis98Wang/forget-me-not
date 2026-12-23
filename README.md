# Forget-Me-Not: Long-horizon Visual Memory for Humanoid Control with Large-Scale Reinforcement Learning

This repository provides the implementation for the paper:

[Forget-Me-Not: Long-horizon Visual Memory for Humanoid Control with Large-Scale Reinforcement Learning](https://forget-me-not-rl.github.io/)\
Nico Bohlinger, Jan Peters, Carmelo Sferrazza

[Paper](https://arxiv.org/abs/2612.12774) / [Project page](https://forget-me-not-rl.github.io/)

## QYRO T1-V2 四足版

**当前分支 `t1-fmn-precision-walk`** 提供 [全向精准落足训练、4090 配置和离线验收](PRECISION_WALK.md)，V2 入口 `./t1.sh lab precision-walk-v2` 默认使用 20 GiB 软预算和独立的存档目录。原入口 `./t1.sh lab precision-walk` 可继续旧实验。[地形示例](docs/t1_precision.svg) 展示前向 ToF、侧后方航点和组合玩具。原有 [FMN 往返](TOY_FMN.md) 保留独立入口。

**[Isaac Lab 3.1 独立环境、R580 预检与 288×190 ToF 对照](LAB31.md)**

本分支用 `./t1.sh lab` 启动 Newton 训练。下文原有命令继续用于 MJX-Warp。

[T1 运行说明、训练与评测](T1.md) · [AI Agent 分卡与续训](AGENTS.md) · [上游演示](https://github.com/amazon-far/forget-me-not/blob/b67573abc67d362c0c9d98946bd89760e75906ff/assets/teaser.gif)

`t1-stairs-velocity` 分支训练双向楼梯和玩具往返。每个地形分别提供五点航点和三维直接速度两种训练方式，共四个独立策略。控制频率 50 Hz，前向 ToF 10 Hz，对角步态 1.65 Hz。

```bash
git clone --branch t1-stairs-velocity https://github.com/ChRis98Wang/forget-me-not.git
cd forget-me-not
unset T1_PYTHON
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=7
./t1.sh install mjx
./t1.sh doctor --device cuda --engine mjx-warp
```

单卡选一条命令。目标轮数包含已完成的训练，重复执行会从各自目录的 `latest.pt` 恢复。

| 任务 | 训练到 50,000 轮 |
| --- | --- |
| 双向楼梯 · 五点 | `./t1.sh bridge --waypoint --until 50000` |
| 玩具往返 · 五点 | `./t1.sh toys --waypoint --until 50000` |
| 双向楼梯 · 直接速度 | `./t1.sh stairs-velocity --until 50000` |
| 玩具往返 · 直接速度 | `./t1.sh toys-velocity --until 50000` |

速度入口从零开始，也可用 `--init-from` 迁移三维速度踏石权重。五点快捷入口首次默认从 `runs/t1_stable_1024/latest.pt` 迁移。详见[四路训练与断点](T1.md#四路训练与断点)和[五点从零训练](T1.md#五点往返与-v25-前向-tof)。旧单坡楼梯仅保留评测与权重迁移。

四个任务默认开启[自适应速度](T1.md#自适应速度)。标称速度为 0.20 m/s。直接速度训练在直行且机身稳定时，前进和倒退指令幅值可分别提高到 0.40 和 0.30 m/s。五点任务在目标较远、方向对齐且机身稳定时，可分别提高到 0.28 和 0.24 m/s。以上为默认指令值，实际速度需评测。旧断点缺少此设置时续训也默认开，追加 `--no-adaptive-speed` 可关闭。

楼梯从第 0 级的 2 cm 升至第 18 级的 20 cm。楼梯与玩具均要求连续两个完整窗口成功率 ≥65% 才升级，玩具还需全程零碰撞才算成功。详见[课程与评测](T1.md#楼梯与玩具课程)、[物理与视觉随机化](T1.md#t1-物理与视觉随机化)。原 `./t1.sh stable` 踏石入口保留。下方为上游 G1 说明。

在服务器另开终端运行 `./t1.sh monitor --logdir runs --port 6007`，即可在[多卡监控页面](T1.md#多卡训练监控)查看当前活跃任务。成功率、奖励、课程和吞吐默认按实验分图显示，按需勾选历史实验对比。点击卡片或放大的单实验曲线可[选定轮次查看和导出反馈](T1.md#选择历史实验和导出训练反馈)，支持复制文本、下载 TXT 和离线快照。用 `--gpu-plan` 对照分卡计划与设备记录，排查分配不符、疑似共卡和日志缺失。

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
