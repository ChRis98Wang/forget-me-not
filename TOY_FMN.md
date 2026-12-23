# T1 玩具往返 · 单一 FMN 策略记忆

`t1-toy-fmn` 从 `t1-toy-avoidance` 的 `21e69e1` 分出。新入口是 `./t1.sh toys-fmn`，等价于 `./t1.sh server --fmn-toys`。旧入口 `./t1.sh toys --waypoint` 仍可跑原始基线。两个入口使用独立输出目录。混合版 `t1-toy-memory` 的外部点缓存、地面拟合、动作修正头均未引入。

按 [Forget-Me-Not 原论文](https://arxiv.org/html/2612.12774v1) 图 2、式 1–5、附录 A 和 C 的方法组织记忆、动作头、辅助监督和跨帧梯度。T1 保留四足 IK、步态时钟、V25 深度、玩具任务和航点接口。单卡 Torch 训练和玩具占用分类是本项目的适配。

## Isaac Lab 3.1 · 五维航点 · 20 GiB

在 `t1-toy-fmn` 分支使用 `./t1.sh lab toys-fmn`。普通 `lab toys` 继续运行旧五点策略。新入口使用 Isaac Lab 3.1 的 Newton MJWarp、paper 模型和各自独立的 Actor 与 Critic 记忆。训练启动时会核对单卡和依赖。物理 500 Hz，策略 50 Hz，ToF 10 Hz。新任务默认运行 50,000 轮。

| 项目 | 新 Lab FMN 任务 | 4004 上的旧 MJX V3 |
| --- | --- | --- |
| 采样 | 1,024 环境 × 64 步 | 512 环境 × 128 步 |
| 每轮样本与优化 | 65,536 步，4 epochs × 2 minibatches | 同左 |
| 序列反传 | 64 控制步，1.28 秒 | 128 控制步，2.56 秒 |
| 玩具 | L4 起步，最低 L4，16 个 | 按服务器本地配置 |
| 课程升级 | 连续两个完整窗口零碰撞往返率 ≥65% | 同左 |
| 随机化 | deploy，V25 全分辨率采集及降采样 | deploy，V25 |
| 速度 | 标称 0.20 m/s，前进上限 1.0，倒退默认上限 0.24 | 历史存档默认 0.28 / 0.24 |
| 优化器 | 从零 Actor 初始 3e-6，自适应。Critic 和里程计 3e-5 | 原配置固定 3e-5 |

缩短的是本轮反传时间范围。40 个近期和 160 个长期槽位仍跨轮保留，旧轮的记忆不跨轮反传。要对照旧序列长度，在新实验第一次启动时增加 `--num-envs 512 --steps 128`，保持独立输出目录。跨引擎使用 `--init-from /实际路径/latest.pt` 代替 `--fresh`，重新初始化优化器、课程、视觉进度和轮次。当前 GPU 0 的旧策略已连续大量去程出界，建议 Lab 第一次做从零对照，保留原训练目录和进程。

### 4004 Agent 操作

确认分配了空闲卡后再启动。已有环境可直接复用，不在有本地课程改动的旧目录执行覆盖更新。以下命令在新的检出目录运行。首次检出只执行一次，复用环境的变量在每个新终端导出。

```bash
cd /mnt/cfs/wangshuai
git clone --single-branch -b t1-toy-fmn https://github.com/ChRis98Wang/forget-me-not.git forget-me-not-fmn-lab31
cd forget-me-not-fmn-lab31
export T1_LAB31_VENV=/mnt/cfs/wangshuai/forget-me-not-lab31/.venv-t1-lab31
```

预检会验证已有环境的安装标记、软件版本和实际 GPU 运算。缺少该环境时先执行 `unset T1_LAB31_VENV`，再按 [Lab 安装指南](LAB31.md) 在当前分支安装。保留服务器已有驱动。先验证求解器、视觉和训练链路，再用正式并行数跑 40 轮。每一步确认通过后继续。

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${GPU:?set GPU to an assigned free device}"
./t1.sh lab smoke toys-fmn &&
  ./t1.sh lab toys-fmn --fresh --iterations 40 --timing-every 5
```

默认输出 `runs/t1_lab31_toys-fmn`。检查 `config_0.json` 中的 `engine=isaaclab`、`lab_tof=v25`、`lab_fused_tof=true`、`fmn_toys=true`、`critic_memory_tag=true_step`、`toy_objective=footprint_v3`、`env.command_mode=waypoint`、`env.waypoint_forward_cap=1.0`、`course.level_floor=4`。首轮应有 `toy_count=16`。通过后在相同目录续到 50,000 轮，沿用已保存的微批、Actor 学习率、优化器和进度。

```bash
./t1.sh lab toys-fmn --until 50000 --timing-every 20
```

### 如何验收 2 秒目标

看板用这一版代码启动，沿用既有日志目录和端口。每轮 65,536 个新样本对应 32,768 样本/秒的最低吞吐。排除编译和自动选档阶段，检查最近至少 20 个稳定轮次，先核对完整更新比例，再比较耗时。只有 `rollout_samples=65536`、`ppo_steps=ppo_planned_steps=8`、`kl_stop=0` 且 `wall_iteration_s≤2` 才计达标。小批短测、减少 epochs 或提前中断都不计达标。2 秒是验收目标，实际值依赖服务器。

* `iteration_s` 统计采样和 PPO，`wall_iteration_s` 另含当轮存档，截止于写控制台和 TensorBoard 前。`ppo_updates_per_s` 用成功提交的优化器步数除以采样和更新的合计时间。只有 1/8 更新的轮次可能显示较高的样本吞吐。
* 第一轮和每隔 `--timing-every N` 轮采样分段时间。CUDA 事件记录当前流间隔，含 CPU 提交间隙。看 `stage_policy_s`、`stage_physics_s`（含 IK）、`stage_task_s`、`stage_observe_s`（含 ToF）、`stage_reset_s` 和 `stage_other_s`（含缓存、状态统计和 GAE）。MJX 合计环境耗时记为 `stage_env_s`。设 0 可关闭。
* 首批 KL 在任何更新前测量，应接近 0。如果首批拒绝，下一轮关闭已启用的 K/V 缓存和 TF32。若首批正常而后续过大，`--adaptive-actor-lr` 只调下一轮 Actor 学习率，保留 0.015 的 KL 拒绝阈值。用 `actor_lr`、`actor_lr_next`、`first_minibatch_kl` 和 `last_minibatch_kl` 区分两种情况。也要检查 `numeric_reset`、`epa_reset`、去程出界和到达率。
* `--cuda-budget-gib 20` 使用 PyTorch 原生分配器。按阶段扣除其他进程及 Newton、Warp 等已占用的显存，再预留 1 GiB。属于整卡软预算，无法限制其他分配器在阶段内的增长。观察 `device_used_mib`、`collect_peak_mib`、`ppo_peak_mib`、`batch_retries`。CUDA 内存不足时自动微批会减半重试，物理引擎或优化器自身报错会停止。
* 预算允许时，两个记忆库缓存本轮的 K/V 投影，1,024 环境约 4.72 GiB，随模型更新重建。重放前释放，PPO 重新计算带梯度的投影。64 步配置从 64 个环境的完整轨迹起测，按实际峰值和每次尝试耗时决定能否试 128、256、512。可用 `--no-rollout-kv`、`--no-tf32`、`--no-lab-fused-tof` 分别做对照。新建目录做对照时保持其他参数相同。

### 航点、步态与奖励

策略收到的命令始终为 `[xʰ, yʰ, sin(Δψ), cos(Δψ), T_remain]`，不添加速度通道。前向调速只读航点、身体姿态和上一拍步态速度。直线、居中、姿态稳定且有足够制动距离和时间时才允许接近 1.0 m/s。步态频率由 1.65 Hz 平滑升到 3.5 Hz，保留 IK 的 18 cm 步幅限制。新存档回放与推理沿用同一上限。目标速度与实测速度分开记录，高速段是目标绝对速度大于 0.5 m/s 的控制步。监控 `fast_cmd_fraction`、`fast_target_abs_vx`、`fast_measured_abs_vx` 及碰撞率，检查策略能否跟上。

Lab FMN 默认开启 `--route-guard`。原有航点、碰撞、超时和成功条件保持不变。新增项在路径中线两侧 14 cm 内对横向移动不扣分，超过后对误差缩小或恶化给最多 ±0.12。靠近场地侧边仍向外或机身朝向接近出界且继续恶化时，各最多扣 0.35。支持 `--no-route-guard` 对照。

### 原引擎继续训练的备选命令

若需要保留 MJX 优化器和 128 步反传，选用下列命令。旧存档未指定上限时沿用此前的速度逻辑。将 `PT` 指向真实的 V3 检查点，使用空闲卡和全新输出目录。不要把这条命令用于 Lab 的目录。

```bash
./t1.sh toys-fmn --engine mjx-warp --resume "$PT" --out runs/t1_toys_fmn_v3_fast_l4 \
  --level-floor 4 --route-guard --adaptive-speed --forward-cap 1.0 \
  --adaptive-actor-lr --actor-lr 3e-6 --cuda-budget-gib 20 --batch-envs auto --rollout-kv --until 50000
```

## 旧 MJX V3 仅调整微批

适用于 4004 上的 **FMN 玩具 V3**。先核对原目录和最新存档，等这一路正常保存并退出后再更新和启动。其他卡上的旧玩具、学生蒸馏、楼梯可以继续跑。沿用已分配的显卡、解释器和缓存。下方的 `OUT` 要指向当前 V3 的真实输出目录，不要新建同名任务。

```bash
test "$(git branch --show-current)" = t1-toy-fmn &&
git pull --ff-only origin t1-toy-fmn &&
test -s "${OUT:?set OUT to the current FMN V3 run}/latest.pt" &&
./t1.sh toys-fmn --engine mjx-warp --out "$OUT" --resume "$OUT/latest.pt" \
  --batch-envs auto --until 50000
```

续训继承检查点的环境数、采样步数、PPO epochs、minibatches、学习率、优化器、课程和视觉进度。每个环境从新回合起步。请勿同时传 `--fresh` 或 `--init-from`。旧存档未指定 `--batch-envs auto` 时仍沿用原宽度。CUDA 新任务默认开启自动模式。固定宽度可传 `--batch-envs 8`。

以 512 环境 × 128 步、4 epochs、2 minibatches 为例，每轮仍是 65,536 条新样本，完整更新有 8 次 Adam step。每个环境的 128 步整段反传。微批只在环境维拆分，按该批实际环境数给梯度加权，累积完才进行 KL 判断、分组裁剪和参数更新。浮点求和顺序可能变化。

| 每个微批的环境数 | 每次 Adam 更新前的微批数 | 完整一轮前向与反传次数 |
| ---: | ---: | ---: |
| 32 | 8 | 64 |
| 16 | 16 | 128 |
| 8 | 32 | 256 |

* 自动模式从每个微批约 4,096 个控制步开始，最多 64 环境，且不超过一个 minibatch。对 128 步配置依次试 32、16、8。每档用 4 轮有实际更新的训练，跳过首轮预热，比较后三轮每次尝试的耗时中位数。一次 KL 拒绝也计一次尝试，零更新轮和显存重试轮不参与计时。没有额外的训练更新。512 步配置默认从 8 开始，不再向下测速。
* PPO 前向或反传时若 PyTorch 报显存不足，自动模式丢弃当前 minibatch 的不完整梯度和统计，宽度减半，按原环境顺序重试。此前完成的更新保留。宽度 1 仍失败、仿真或优化器报错会正常抛出。故障后以回退宽度为上限重新选档。
* `batch_envs_used` 为当轮最后实际宽度，`ppo_microbatches` 为完整计算的微批数，包含触发 KL 早停的 minibatch，排除因显存不足被丢弃的计算。`batch_retries` 记录本轮显存回退次数。看板和进度导出均显示这些指标。`batch_tuned=1` 时，`batch_envs_next` 是选定的下一轮宽度。选定结果随检查点保存，下次续训省略 `--batch-envs` 即可复用，显式传 `auto` 会重新测速。
* 采样阶段每轮只快照一次 Actor 和 Critic 的初始记忆。每个 20 ms 控制步仍计算本体、步态时钟、里程计和动作，只有新图像到达的环境搬运整份记忆。重放时共享帧索引、重置位置和里程计积分计算，Actor 与 Critic 的记忆、位姿来源、槽位选择和权重保持独立。历史梯度边界、奖励与成功条件保持原设置。

选档完成后按同样样本量比较 20 轮以上的 `collect_s`、`update_s`、`samples_per_s`、`peak_cuda_mib` 和 `kl_stop`。如需在单独分配的空闲 GPU 上用同一批合成数据比较 PPO 更新，执行下面的命令。它使用填满的两份记忆、固定随机种子和零学习率，比较最后一个 minibatch 裁剪后的梯度。结果不含物理仿真、在线采样和存档耗时。

```bash
"$T1_PYTHON" tools/t1_fmn_bench.py --device cuda --batch-envs 8 16 32
```

## 从 L4 的 16 个玩具开始

首次使用 `./t1.sh toys-fmn` 启动或 `--init-from` 迁移时，默认从 L4 开始，场上同时启用 16 个玩具。L-3、L-2、L-1 分别为 1、2、3 个真实玩具。L0 仍为 4 个，后续依次为 6、8、12、16、20、24、32、48、64、96 个。玩具体积、地形范围、航点、碰撞判定和视觉随机化保持一致。同种子下按相同随机次序逐个启用玩具，便于对照。热身的成功率请单独看，对比原任务可固定 `./t1.sh eval --checkpoint "$PT" --terrain toys --difficulty 0 --episodes 32 --seed 2027`。

* 每个晋级窗口至少 2,048 个当前等级结束回合，连续两个窗口全程零碰撞往返率 ≥65% 才升一档。恰好 2,048 回合时至少要赢 1,332 次。并行最后一批同时结束的回合全部参与判定。升级和降级只在回合结束时生效，旧等级仍在进行的回合不会计入下一档门槛。
* 连续两个完整窗口零碰撞率低于 20% 时降一档。未设下限时最低 L-3，Lab FMN 默认最低 L4。达到 20% 且低于 65% 时保持原级并重置连续计数。仅到达、轻碰或进入回程不会晋级。监控器会按当前窗口长度提示尚需的胜场及剩余回合。
* 新 FMN 课程可显式指定 `--start-level 0` 从 4 个玩具开始，或 `--start-level -3` 从 1 个玩具开始。旧版 64 步五点入口可显式加 `--start-level -3` 采用新课程。续训以保存的等级、窗口进度和规则为准。切换课程须将已保存的权重用 `--init-from` 迁入新目录。
* 固定评估时传 `--difficulty -0.3`、`-0.2` 或 `-0.1` 分别测试 1、2、3 个玩具。不指定时默认按检查点记录的地形和难度评估。

`python tools/t1_toy_overlap.py` 可以复现几何对照。种子 42 到 10041，沿五段航点直线平移 T1 站姿的足轮矩形，航向与当前段一致。4 个玩具时，7,229 / 10,000 组至少有一处平面投影相交，16 个时是 9,957 / 10,000。未模拟摆动、抬脚、转角插值、跟踪偏差和实际接触，不能把相交率当作碰撞率。

## 玩具五点奖励 v3

新开 `toys-fmn` 默认启用 `toy_corridor=true`、`toy_objective=footprint_v3`。这是 T1 的任务奖励，保留已有 FMN 网络、相机处理、五维 TGI 命令和步态时钟。仿真玩具几何用于碰撞、奖励、训练标注和深度生成，控制器不读玩具坐标。楼梯、速度控制和旧版五点入口的默认奖励均不变。

* **横移。** 前进或倒退时，速度跟踪和进度都沿当前线段的纵轴计算。取消横向速度纠偏扣分和额外横偏扣分，保留基础位置代价 `1.5 × 横偏²`，横偏以米计。偏离 10 cm 每步扣 0.015，不会因横向移动获得前进分。目标在侧面或已错过时，重新按接近实际目标的距离计分。航向、过点半径、停稳和出界规则保留。
* **减速。** 朝目标移动时，正向进度按减速后的参考速度计分，分母下限为巡航速度的一半。沿目标方向的步均速度超出参考值 0.015 m/s 后开始扣分，每步最多扣 0.45。依据线段投影判定，监控中的机身速度绝对值均值仅作参考。
* **分段。** 中间航点、远端和等待结束分别给本段无碰撞加分 3、6、4.5。过点当步及持续接触都计入该段。撞过一次后，下一段仍可拿无碰撞加分。回到家仅全程零碰撞才有额外 64 分并计为成功。碰撞到达仍有基础完成分，以免策略在终点前滞留。
* **预判。** 低位足端和轮子沿去程或回程方向的预警距离从 12 cm 增至 24 cm，距障碍边缘 6 cm 内保持原峰值。已抬过障碍、位于脚后方或尚未启用的玩具不产生额外前瞻扣分。真实接触阈值、首次碰撞扣分和晋级阈值均保持不变。

用 `test_toy_corridor.py` 可复算路线分。在直线段距目标 60 cm 处开始，跟踪自适应纵向速度，横移 0.10 m/s 持续 40 步。相对沿中线走的累计路线损失，去程从 32.91 降至 0.133，倒退回程从 32.96 降至 0.133。未计入碰撞或姿态项。此检查只能验证设计方向，不能预报成功率。

## 原 MJX 长序列配置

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

先做完整长度的小批测试。检查 `config_0.json` 里的 `fmn_toys=true`、`command_mode=waypoint`、`steps=512`、`critic_memory_tag=true_step`、`toy_objective=footprint_v3`、`course.level=4` 和首轮日志 `toy_count=16`，确认 `numeric_reset`、`ppo_steps` 和显存峰值。

```bash
./t1.sh toys-fmn --fresh --num-envs 32 --batch-envs 4 --minibatches 2 \
  --epochs 1 --iterations 2 --out runs/smoke_fmn_32
```

本次从零训练。使用新的空目录，随机初始化，显式选择 16 个玩具。第一次启动带 `--fresh`，不加载旧权重。

```bash
./t1.sh toys-fmn --fresh --start-level 4 --toy-corridor --engine mjx-warp \
  --out runs/t1_toys_fmn_v3_l4 --until 50000
```

同目录续训用 `./t1.sh toys-fmn --out runs/t1_toys_fmn_v3_l4 --until 50000`，自动加载 `latest.pt`。存档恢复参数、优化器和课程，各机器人从新回合开始。第一轮保存后每 10 轮保存一次，每 250 轮归档。若只做短测可把正式命令改成 `--until 100`，完成后再续训。

旧五点基线继续原有运行不会变成 v3。旧 v1 存档可按原规则续训，v2 存档跨版本会被拒绝。仅在要做单独的迁移对照时，使用 `--init-from` 和不同的新目录。迁移旧基线时严格检查模型参数，保留 Actor、GRU 和动作分布，重新初始化独立记忆 Critic、占用头、优化器、课程和视觉扰动进度。

### MJX 长序列训练设置与资源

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

比较不同奖励时，从同一份已归档五点权重开始，保持种子、环境数、PPO 和随机化一致。下列两条命令分别使用独立目录，可按顺序在一张卡上执行。若只跑一组，优先 v3。先看 100 轮，默认共 52,428,800 个新增样本。之后去掉 `--init-from`，用相同目录并提高 `--until` 续训。

```bash
./t1.sh toys-fmn --init-from "${PT:?choose a saved waypoint checkpoint}" --toy-corridor \
  --out runs/t1_toys_fmn_v3_transfer --until 100
./t1.sh toys-fmn --init-from "$PT" --no-toy-corridor \
  --out runs/t1_toys_fmn_v1_control --until 100
```

想沿用原 64 步训练配置只测奖励，在此分支使用 `./t1.sh toys --waypoint --toy-corridor`，显式指定相同旧权重、超参数及新输出目录。切换网络或奖励都请用新目录，避免误续旧基线。

使用当前分支的监控器查看报告中“奖励 分段避障 v3”和“分段效果”。首碰事件按发生轮次记录，可能属于尚未结束的回合。下列指标按已结束回合计数，每个回合只计一次，能跨采样批次累计。旧日志缺失字段或分母为零时不推算比率。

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
OUT=runs/t1_toys_fmn_v3_l4
args=(--checkpoint "$OUT/update_0000250.pt" --terrain toys --difficulty 0 \
      --episodes 32 --seed 2027 --dr-preset deploy --vision-dr v25 --vision-steps 30000)
./t1.sh eval "${args[@]}" --output "$OUT/normal.json"
./t1.sh eval "${args[@]}" --clear-long-return --output "$OUT/no_long_at_turn.json"
./t1.sh eval "${args[@]}" --occlude-return --output "$OUT/occluded.json"
```

`--clear-long-return` 在正式进入回程时只清一次长期槽。近期 40 帧、已保持的读出、最新 CNN 特征、GRU、步态和控制状态保留，后续仍可形成新长期记忆。逐回合记录 `long_entries_removed`。先确认确实进入回程且移除了长期槽，再看 `toy_back_events_per_return`、到达率和 `clean_rate`。去程已经碰撞的回合即使回程完美也无法变为零碰撞成功，需单独看回程事件。原生 MuJoCo 与 MJX-Warp 训练结果分开报告。
