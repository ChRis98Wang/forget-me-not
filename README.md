# Forget-Me-Not: Long-horizon Visual Memory for Humanoid Control with Large-Scale Reinforcement Learning

This repository provides the implementation for the paper:

[Forget-Me-Not: Long-horizon Visual Memory for Humanoid Control with Large-Scale Reinforcement Learning](https://forget-me-not-rl.github.io/)\
Nico Bohlinger, Jan Peters, Carmelo Sferrazza

[Paper](https://arxiv.org/abs/2612.12774) / [Project page](https://forget-me-not-rl.github.io/)

## QYRO T1-V2 四足版

[T1 运行说明、训练与评测](T1.md) · [上游演示](https://github.com/amazon-far/forget-me-not/blob/b67573abc67d362c0c9d98946bd89760e75906ff/assets/teaser.gif)

五点往返和 V25 前向 ToF 可用 `./t1.sh stairs --waypoint --dr-preset deploy --vision-dr v25`，也可将 `stairs` 换为 `bridge` 或 `toys`。固定 112°×82° 视场，原始光轴深度 288×190。详见[五点训练、部署接口和回放](T1.md#五点往返与-v25-前向-tof)。

已有踏石权重可用 `./t1.sh toys` 训练玩具往返、`./t1.sh stairs` 训练登顶和倒退下楼、`./t1.sh bridge` 训练上下楼往返。三种任务独立保存，详见[迁移与评测](T1.md#楼梯和玩具往返)。

要同时增强物理和前向 ToF，可用 `./t1.sh toys --dr-preset deploy --vision-dr strong --out runs/t1_toys_dr`。楼梯和踏石任务也支持相同参数。旧断点保留原设置。详见[随机化范围和对照评测](T1.md#t1-物理与视觉随机化)。

T1 使用独立的 MJX-Warp + PyTorch 入口。Linux 单卡训练从平地开始，按往返成功率逐级增加踏石难度。默认使用前向 ToF 窗口估算外参、10 Hz 深度、50 Hz 动作和 1.65 Hz 对角步态时钟。无需子模块、数据集或预训练权重。

```bash
git clone https://github.com/ChRis98Wang/forget-me-not.git
cd forget-me-not
git switch t1-challenges
unset T1_PYTHON
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=7
./t1.sh install mjx
./t1.sh doctor --device cuda --engine mjx-warp
./t1.sh stable
```

首次用 `./t1.sh stable` 从零训练 1024 个环境，目录非空时拒绝启动。后续用 `./t1.sh server --stable --out runs/t1_stable_1024` 续训已有 latest.pt。新策略用仿真位姿生成路线纠偏指令，部署需外部位姿估计。详见 [T1.md](T1.md)。下方为上游 G1 说明。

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
