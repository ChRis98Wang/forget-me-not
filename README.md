# Forget-Me-Not: Long-horizon Visual Memory for Humanoid Control with Large-Scale Reinforcement Learning

This repository provides the implementation for the paper:

[Forget-Me-Not: Long-horizon Visual Memory for Humanoid Control with Large-Scale Reinforcement Learning](https://forget-me-not-rl.github.io/)\
Nico Bohlinger, Jan Peters, Carmelo Sferrazza

[Paper](https://arxiv.org/abs/2612.12774) / [Project page](https://forget-me-not-rl.github.io/)

## QYRO T1-V2 四足版

[T1 运行说明、训练与评测](T1.md) · [上游演示](https://github.com/amazon-far/forget-me-not/blob/b67573abc67d362c0c9d98946bd89760e75906ff/assets/teaser.gif)

`t1-stairs-velocity` 分支新增速度指令上下楼梯。`./t1.sh stairs-velocity` 从零训练双向楼梯，默认累计 **50,000 轮**。加 `--challenge stairs` 可训练登顶、停稳、倒退下楼。两条命令分别保存，再次执行从各自的 `latest.pt` 续训。策略接收 `[vx, vy, gyro_z]`，无需路线位姿。保留 50 Hz 控制、1.65 Hz 对角步态、10 Hz 前向 ToF，默认启用 `deploy` 物理与 V25 视觉随机化。

```bash
git clone --branch t1-stairs-velocity https://github.com/ChRis98Wang/forget-me-not.git
cd forget-me-not
unset T1_PYTHON
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=7
./t1.sh install mjx
./t1.sh doctor --device cuda --engine mjx-warp
./t1.sh stairs-velocity
```

楼梯从第 0 级的 2 cm 升至第 18 级的 20 cm。楼梯与玩具均要求连续两个完整窗口成功率 ≥65% 才升级，玩具还需全程零碰撞才算成功。详见[速度指令、迁移与评测](T1.md#速度指令上下楼梯)和[三路五点任务续训](T1.md#三路五点任务续训至-50000-轮)。

原有的[五点往返与 V25 前向 ToF](T1.md#五点往返与-v25-前向-tof)、[路线纠偏与玩具任务](T1.md#楼梯和玩具往返)、[物理与视觉随机化](T1.md#t1-物理与视觉随机化)及 `./t1.sh stable` 踏石入口均保留。下方为上游 G1 说明。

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
