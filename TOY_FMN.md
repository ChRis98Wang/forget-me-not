# T1 玩具往返 · 单一 FMN 策略记忆

`t1-toy-fmn` 从 `t1-toy-avoidance` 的 `21e69e1` 分出。新入口是 `./t1.sh toys-fmn`，等价于 `./t1.sh server --fmn-toys`。旧入口 `./t1.sh toys --waypoint` 仍可跑原始基线。两个入口使用独立输出目录。混合版 `t1-toy-memory` 的外部点缓存、地面拟合、动作修正头均未引入。

按 [Forget-Me-Not 原论文](https://arxiv.org/html/2612.12774v1) 图 2、式 1–5、附录 A 和 C 的方法组织记忆、动作头、辅助监督和跨帧梯度。T1 保留四足 IK、步态时钟、V25 深度、玩具任务和航点接口。单卡 Torch 训练和玩具占用分类是本项目的适配。

## 在服务器独立启动

使用分配给本次实验的空闲卡。进入新检出目录后，在同一个 shell 配置原来可用的 MJX-Warp 环境。下例用 `GPU` 表示已分配的物理卡号。请勿修改正在运行的仓库。

```bash
git clone -b t1-toy-fmn --single-branch https://github.com/ChRis98Wang/forget-me-not.git forget-me-not-toy-fmn
cd forget-me-not-toy-fmn
export T1_PYTHON=/mnt/cfs/wangshuai/forget-me-not-mjx-warp/.venv-t1-mjx/bin/python
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${GPU:?set GPU to the assigned device}"
export JAX_COMPILATION_CACHE_DIR=/tmp/forget-me-not-t1-jax-cache
./t1.sh doctor --device cuda --engine mjx-warp
```

先做完整长度的小批测试。检查 `config_0.json` 里的 `fmn_toys=true`、`command_mode=waypoint`、`steps=512`、`critic_memory_tag=true_step`，确认 `numeric_reset`、`ppo_steps` 和显存峰值。

```bash
./t1.sh toys-fmn --fresh --num-envs 32 --batch-envs 4 --minibatches 2 \
  --epochs 1 --iterations 2 --out runs/smoke_fmn_32
```

正式训练任选一种初始化。A 从零开始，B 从原五维玩具策略的**已保存归档**迁移。请预先将 `PT` 设为旧检出中 `runs/t1_toys_avoidance_wp_1024` 下的实际存档绝对路径。不要把监控器最后一轮当成必然存在的存档。

```bash
# A
./t1.sh toys-fmn --fresh --out runs/t1_toys_fmn_waypoint --until 50000

# B
./t1.sh toys-fmn --init-from "${PT:?select a saved waypoint checkpoint}" \
  --out runs/t1_toys_fmn_transfer --until 50000
```

迁移旧版时先严格检查原模型参数，保留 Actor、GRU 和动作分布，重新初始化独立记忆 Critic、占用头、优化器、课程和视觉扰动进度。新存档续训去掉 `--fresh` 和 `--init-from`，沿用同一 `--out`，自动加载 `latest.pt`。续训恢复参数和优化器，各机器人从新回合开始。第一轮保存后每 10 轮保存一次，每 250 轮归档。

### 默认训练设置与资源

| 项目 | 设置 |
| --- | --- |
| 训练 | 单卡 MJX-Warp、paper、1,024 环境、512 步、每轮 524,288 样本 |
| PPO | 4 epochs，8 minibatches，每次 8 个环境累积梯度，保持完整 512 步轨迹 |
| 优化 | γ 0.99，GAE λ 0.70，PPO clip 0.1，分组梯度范数上限 3，目标 KL 0.015 |
| 学习率 | 从零 3e-5，迁移 2e-5，保留 T1 固定学习率和 KL 保护 |
| 任务 | 五个顺序目标，正走去、停稳、倒退回。标称 0.20 m/s，自适应速度，deploy 物理随机化和 V25 视觉随机化 |
| 晋级 | 保持原奖励和碰撞定义。完整往返全程零碰撞，连续两个 2,048 回合窗口达到 65% |

每轮样本量是原来 64 步版的 8 倍。用新增样本数和同等级完整窗口比较。6,250 轮等于旧版 50,000 轮的样本量。若满配跑 50,000 轮为 262.144 亿样本。相机随机化强度按控制步增长，约第 59 轮到达满强度，之后新回合采样新参数。

1,024 环境下，单份策略状态约 1,207 MiB，价值状态约 1,205 MiB，典型的 103 帧深度缓存约 1,217 MiB。还需计入起始和当前状态、环境、优化器、激活等，三项之和不能当成峰值。更新时内存不足先调 `--batch-envs 4`，采样时不足可用 `--num-envs 512 --minibatches 4`。单卡峰值和吞吐需要在目标机实测。

## 信息和梯度

1. **航点命令不变。** 每个 20 ms 控制周期只给当前目标的 `[x_h, y_h, sin(Δψ), cos(Δψ), T_remain]`。机身航向系，前正左正，目标航向减当前航向，最后一维为回合剩余秒数。网络内位置除以 5，时间除以 50。没有前方玩具坐标和全局定位输入。上层负责生成并切换局部目标。
2. **一套策略记忆。** 当前 44 维本体含步态时钟、5 维航点和 CNN 的 64 维深度特征，在新帧到达时一起编码为 256 维。六层八头 Transformer-XL 逐层查询历史，缓存当前各层输入。40 个近期槽和 160 个长期槽按首层累计注意力更新。本体 GRU 在 50 Hz 估计平移和偏航，更新相对位姿标签。
3. **一个动作头。** 10 Hz 记忆读出和 50 Hz 当前观测编码共同生成 12 维策略均值，经过原 T1 步态控制。CNN 接收既有的 288×190 到 72×42 深度预处理结果。回放和部署不加载价值网络和玩具占用头。
4. **训练辅助目标。** 保留地形、速度、站立和里程计目标及原玩具相对高度损失。新增一个线性层，仅从归一化后的记忆读出预测 9×9 玩具占用，不读当前观测旁路。仿真高程相对地面超过 12.5 mm 标为正格。按新帧计算加权二元交叉熵，正格权重 4，训练 logits 加 log(4) 做校正，分类损失系数 0.2。梯度回到 TXL 和融合编码器，不经占用预测改写关节动作。
5. **独立训练记忆。** Critic 按上游 `copy_actor / true_step` 思路独立建网，使用仿真高度、速度和真实位移。真实位移只更新 Critic 位姿标签。Actor 和 Critic 各记录自己的槽位选择，PPO 期间固定各自的选择以便批量重放。跨 rollout 保留记忆值，梯度只在当前 rollout 内传递，回合结束清零。学习到的位姿增量和离散筛选不接收策略梯度。512 步允许跨约 102–103 个新相机帧反传，不保证每个早期观测都会被保留。

## 看策略是否真的利用了玩具记忆

监控器分别显示前方 0.40–1.30 m 与近身 −0.56–0.40 m 的占用查准率和召回率，及 `toy_occ_loss`。只统计新帧，分母为零记 0。旧高度阈值诊断 `toy_map_*` 独立保留。先对比相同地形和训练样本量下的零碰撞成功率、到达率、首碰阶段与失败类型，再看网格指标。不要把占用分类分数当成任务成功率。

同一归档、同一批种子、满强度 V25，做原生 MuJoCo 配对评测。下例选择已训练到 250 轮的存档。

```bash
OUT=runs/t1_toys_fmn_waypoint
args=(--checkpoint "$OUT/update_0000250.pt" --terrain toys --difficulty 0 \
      --episodes 32 --seed 2027 --dr-preset deploy --vision-dr v25 --vision-steps 30000)
./t1.sh eval "${args[@]}" --output "$OUT/normal.json"
./t1.sh eval "${args[@]}" --clear-long-return --output "$OUT/no_long_at_turn.json"
./t1.sh eval "${args[@]}" --occlude-return --output "$OUT/occluded.json"
```

`--clear-long-return` 在正式进入回程时只清一次长期槽。近期 40 帧、已保持的读出、最新 CNN 特征、GRU、步态和控制状态保留，后续仍可形成新长期记忆。逐回合记录 `long_entries_removed`。先确认确实进入回程且移除了长期槽，再看 `toy_back_events_per_return`、到达率和 `clean_rate`。去程已经碰撞的回合即使回程完美也无法变为零碰撞成功，需单独看回程事件。原生 MuJoCo 与 MJX-Warp 训练结果分开报告。
