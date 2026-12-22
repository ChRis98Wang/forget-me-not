# T1 玩具往返 · 单一 FMN 策略记忆

`t1-toy-fmn` 从 `t1-toy-avoidance` 的 `21e69e1` 分出。新入口是 `./t1.sh toys-fmn`，等价于 `./t1.sh server --fmn-toys`。旧入口 `./t1.sh toys --waypoint` 仍可跑原始基线。两个入口使用独立输出目录。混合版 `t1-toy-memory` 的外部点缓存、地面拟合、动作修正头均未引入。

按 [Forget-Me-Not 原论文](https://arxiv.org/html/2612.12774v1) 图 2、式 1–5、附录 A 和 C 的方法组织记忆、动作头、辅助监督和跨帧梯度。T1 保留四足 IK、步态时钟、V25 深度、玩具任务和航点接口。单卡 Torch 训练和玩具占用分类是本项目的适配。

## 从一个玩具开始

首次使用 `./t1.sh toys-fmn` 启动或 `--init-from` 迁移时，默认从 L-3 开始。L-3、L-2、L-1 分别为 1、2、3 个真实玩具。L0 仍为 4 个，后续依次为 6、8、12、16、20、24、32、48、64、96 个。玩具体积、地形范围、航点、碰撞判定和视觉随机化保持一致。同种子下按相同随机次序逐个启用玩具，便于对照。热身的成功率请单独看，对比原任务可固定 `./t1.sh eval --checkpoint "$PT" --terrain toys --difficulty 0 --episodes 32 --seed 2027`。

* 每个晋级窗口至少 2,048 个当前等级结束回合，连续两个窗口全程零碰撞往返率 ≥65% 才升一档。恰好 2,048 回合时至少要赢 1,332 次。并行最后一批同时结束的回合全部参与判定。升级和降级只在回合结束时生效，旧等级仍在进行的回合不会计入下一档门槛。
* 启用热身的课程连续两个完整窗口零碰撞率低于 20% 时降一档，最低 L-3。处于 20% 到 65% 之间时保持原级并重置连续计数。仅到达、轻碰或进入回程不会晋级。监控器会按当前窗口长度提示尚需的胜场及剩余回合。
* 首次启动显式加 `--start-level 0` 可跳过热身，使用原先四玩具起步、按到达率降档的规则。旧版 64 步五点入口可显式加 `--start-level -3` 采用新课程。续训以保存的等级、窗口进度和规则为准。切换课程须将已保存的权重用 `--init-from` 迁入新目录。
* 固定评估时传 `--difficulty -0.3`、`-0.2` 或 `-0.1` 分别测试 1、2、3 个玩具。不指定时默认按检查点记录的地形和难度评估。

## 玩具五点奖励 v2

新开 `toys-fmn` 默认启用 `toy_corridor=true`、`toy_objective=footprint_v2`。这是 T1 的任务奖励，保留已有 FMN 网络、相机处理、五维 TGI 命令和步态时钟。训练时只有奖励和辅助标注能用仿真玩具几何，控制器不读玩具坐标。楼梯、速度控制和旧版五点入口的默认奖励均不变。

* **横移。** 沿当前线段距目标至少 30 cm 时，额外的纠偏项允许最多左右各 8 cm、横移速度 0.10 m/s。靠近目标的最后 30 至 14 cm 逐步收紧。偏离中线超过 8 cm 时横向速度容差也逐渐消失。原有基础横偏代价、航向、过点半径、停稳、出界和恢复判定仍然有效。
* **减速。** 对准目标并进入 14 cm 范围时，正进度按减速后的参考速度计分，分母下限为巡航速度的一半。沿目标方向的步均速度超出参考值 0.015 m/s 后开始扣分，每步最多扣 0.45。依据线段投影判定，监控中的机身速度绝对值均值仅作参考。
* **预判。** 低位足端和轮子沿去程或回程方向的预警距离从 12 cm 增至 24 cm，距障碍边缘 6 cm 内保持原峰值。已抬过障碍、位于脚后方或尚未启用的玩具不产生额外前瞻扣分。真实接触、首次碰撞、零碰撞奖励和晋级阈值均保持不变。

用 `test_toy_corridor.py` 可复算路线分。在直线段距目标 60 cm 处开始，跟踪自适应纵向速度，横移 0.10 m/s 持续 40 步。相对沿中线走的累计路线损失，去程从 32.91 降至 1.64，倒退回程从 32.96 降至 1.69。未计入碰撞或姿态项。此检查只能验证设计方向，不能预报成功率。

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

先做完整长度的小批测试。检查 `config_0.json` 里的 `fmn_toys=true`、`command_mode=waypoint`、`steps=512`、`critic_memory_tag=true_step`、`toy_objective=footprint_v2`、`course.level=-3` 和首轮日志 `toy_count=1`，确认 `numeric_reset`、`ppo_steps` 和显存峰值。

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

迁移旧版时先严格检查原模型参数，保留 Actor、GRU 和动作分布，重新初始化独立记忆 Critic、占用头、优化器、课程和视觉扰动进度。旧 FMN 存档直接续训会沿用保存时的奖励版本。切换到 v2 请先选择旧存档，用 `--init-from` 写入新目录。新存档续训去掉 `--fresh` 和 `--init-from`，沿用同一 `--out`，自动加载 `latest.pt`。续训恢复参数和优化器，各机器人从新回合开始。第一轮保存后每 10 轮保存一次，每 250 轮归档。

### 默认训练设置与资源

| 项目 | 设置 |
| --- | --- |
| 训练 | 单卡 MJX-Warp、paper、1,024 环境、512 步、每轮 524,288 样本 |
| PPO | 4 epochs，8 minibatches，每次 8 个环境累积梯度，保持完整 512 步轨迹 |
| 优化 | γ 0.99，GAE λ 0.70，PPO clip 0.1，分组梯度范数上限 3，目标 KL 0.015 |
| 学习率 | 从零 3e-5，迁移 2e-5，保留 T1 固定学习率和 KL 保护 |
| 任务 | 五个顺序目标，正走去、停稳、倒退回。标称 0.20 m/s，自适应速度，deploy 物理随机化和 V25 视觉随机化 |
| 晋级 | 保持原碰撞定义。完整往返全程零碰撞，连续两个 2,048 回合窗口达到 65% |

每轮样本量是原来 64 步版的 8 倍。用新增样本数和同等级完整窗口比较。6,250 轮等于旧版 50,000 轮的样本量。若满配跑 50,000 轮为 262.144 亿样本。相机随机化强度按控制步增长，约第 59 轮到达满强度，之后新回合采样新参数。

1,024 环境下，单份策略状态约 1,207 MiB，价值状态约 1,205 MiB，典型的 103 帧深度缓存约 1,217 MiB。还需计入起始和当前状态、环境、优化器、激活等，三项之和不能当成峰值。更新时内存不足先调 `--batch-envs 4`，采样时不足可用 `--num-envs 512 --minibatches 4`。单卡峰值和吞吐需要在目标机实测。

### 单独检验奖励

比较不同奖励时，从同一份已归档五点权重开始，保持种子、环境数、PPO 和随机化一致。下列两条命令分别使用独立目录，可按顺序在一张卡上执行。若只跑一组，优先 v2。先看 100 轮，默认共 52,428,800 个新增样本。之后去掉 `--init-from`，用相同目录并提高 `--until` 续训。

```bash
./t1.sh toys-fmn --init-from "${PT:?choose a saved waypoint checkpoint}" --toy-corridor \
  --out runs/t1_toys_fmn_v2 --until 100
./t1.sh toys-fmn --init-from "$PT" --no-toy-corridor \
  --out runs/t1_toys_fmn_v1_control --until 100
```

想沿用原 64 步训练配置只测奖励，在此分支使用 `./t1.sh toys --waypoint --toy-corridor`，显式指定相同旧权重、超参数及新输出目录。切换网络或奖励都请用新目录，避免误续旧基线。

使用当前分支的监控器查看报告中“奖励 足迹预判 v2”和“分段效果”。首碰事件按发生轮次记录，可能属于尚未结束的回合。下列指标按已结束回合计数，每个回合只计一次，能跨采样批次累计。旧日志缺失字段或分母为零时不推算比率。

| 指标 | 计算与用途 |
| --- | --- |
| 无碰进入回程 / 已结束 | 去程及等待未碰撞并进入回程的回合数 ÷ 全部结束回合数，反映能否干净到达远端 |
| 无碰进入回程 / 进入回程 | 去程及等待未碰撞并进入回程的回合数 ÷ 进入回程的回合数，区分去程碰撞与途中失败 |
| 无碰回家 / 无碰进入回程 | 全程零碰撞成功数 ÷ 无碰进入回程的回合数，回程碰撞、跌倒、出界及超时均算失败 |

第一项乘第三项等于零碰撞往返成功率。需同时看同等级的到达、摔倒和出界，不能仅按平均奖励选权重。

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
