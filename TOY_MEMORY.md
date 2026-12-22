# T1 玩具往返 · 近身障碍记忆实验

分支 `t1-toy-memory` 基于 `t1-toy-avoidance` 的 `21e69e1`。加 `--toy-memory` 才启用新策略分支。V25 前视 ToF、五点航点或直接速度、步态时钟、玩具布局、原奖励和 65% 严格晋级条件都保留。训练仍为 PPO。

## 从已会往返的五点模型迁移

在独立检出目录操作。保留原进程和原输出。让 `CUDA_VISIBLE_DEVICES` 只暴露已分配的可用卡，`T1_PYTHON` 指向原 MJX-Warp 解释器。把 `PT` 指到原五点训练的一个完整存档。建议优先选用已归档的带编号检查点，便于重复对照。以下示例假定 `BASE` 已指向原仓库根目录。

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export JAX_COMPILATION_CACHE_DIR=/tmp/forget-me-not-t1-jax-cache
PT="${BASE:?set BASE to the prior checkout}/runs/t1_toys_avoidance_wp_1024/latest.pt"
OUT=runs/t1_toys_memory_waypoint_1024
"$T1_PYTHON" - "$PT" <<'PY'
import sys, torch
c = torch.load(sys.argv[1], map_location="cpu", weights_only=True)
e = c["env"]
print(c["iteration"], c["profile"], e["terrain"], e["command_mode"], e["camera"])
assert c["profile"] == "paper" and e["terrain"] == "toys"
assert e["command_mode"] == "waypoint" and e["camera"] == "tof_v25"
PY
```

首次用新目录和 `--init-from`。继承已有模型权重，新局部修正头的最后一层为零。重新初始化优化器、课程计数与视觉强度进度，日志轮次从 1 开始。不要对旧目录强行续训或清空目录。

```bash
./t1.sh toys --waypoint --toy-memory --engine mjx-warp \
  --profile paper --init-from "$PT" --out "$OUT" --until 50000 \
  --dr-preset deploy --vision-dr v25 --camera tof_v25 \
  --speed .20 --adaptive-speed --num-envs 1024 --steps 64 \
  --batch-envs 32 --minibatches 8 --epochs 3 --replay packed \
  --lr 2e-5 --target-kl .015 --window 2048
```

已有新版存档后续训。存档自动恢复模型结构、优化器与任务设置。

```bash
./t1.sh toys --waypoint --toy-memory --engine mjx-warp \
  --resume "$OUT/latest.pt" --out "$OUT" --until 50000
```

直接速度版也支持此开关，使用 `./t1.sh toys-velocity --toy-memory`，从速度权重迁移或从零启动。五点权重不能直接转为三维速度策略。

## 如何判断新支路有没有帮助

64 步采样时，视觉扰动约在第 469 轮达到满强度，随机参数在环境下一次重置时更新。建议第 1,000 轮先检查同等级的两个完整窗口，保留旧分支对照。若需严格确认增益，两组实验用同一个归档检查点、相同参数和不同的输出目录，只改变 `--toy-memory` 与 `--no-toy-memory`。

| 指标 | 解释 |
| --- | --- |
| `last_window_rate`、`last_window_arrival_rate` | 以无碰撞往返为主，同时监控到达率、跌倒、出界和超时。不能靠停住或少走来降低碰撞次数。 |
| `toy_first_out_wait_hits`、`toy_first_back_hits` | 同一回合只计一次首碰。两项反映首碰阶段，无法单独计算每一段的条件碰撞率。 |
| `toy_occ_front_precision/recall` | 前方 0.40–1.30 m 三行占用格的查准率、召回率。两项同时低时先看原始深度与相机安装角。 |
| `toy_occ_near_precision/recall` | 后方 0.56 m 至前方 0.40 m 六行。若前方表现好、近身差，优先检查里程计漂移和采集延迟。 |
| `toy_occ_loss`、`toy_delta_abs` | 占用分类训练损失，以及每步 12 个归一化动作修正的平均绝对值。首次迁移修正为零，训练后如果持续为零，应排查是否有足边观测和有效梯度。 |
| `toy_map_precision/recall` | 旧高度头的诊断。只计新帧，用真实机身高度换算阈值，受绝对高度预测偏差影响。新占用头统计所有控制步，二者不能直接相减。 |

前方和近身指标在 PPO 重放时汇总每个区域的格子计数，分母为零时日志记 0。监控网页再对选定轮次取均值。网格指标不等于往返成功率。

### 同种子闭环验证

以下用原生 MuJoCo 在相同 L0 和满强度 V25 下回放。选择固定存档作为 `CANDIDATE`，避免回放期间最新权重发生变化。第一组用旧策略，第二组用新策略，第三组仅关闭同一新策略的逐足修正。第三组仍有原始 CNN 和 Transformer，且训练时共享网络已更新，不能代替独立基线。

```bash
CANDIDATE="$OUT/update_0001000.pt"
common=(--terrain toys --difficulty 0 --episodes 32 --seed 2027
        --vision-dr v25 --vision-steps 30000 --dr-preset deploy)
./t1.sh eval --checkpoint "$PT" "${common[@]}" --output "$OUT/base.json"
./t1.sh eval --checkpoint "$CANDIDATE" "${common[@]}" --output "$OUT/memory.json"
./t1.sh eval --checkpoint "$CANDIDATE" "${common[@]}" --disable-toy-correction \
  --output "$OUT/no_correction.json"
```

对照 `summary.clean_rate`、`arrival_rate`、`mean_toy_events`、`toy_back_events_per_return` 和失败类型。原生 MuJoCo 结果单列，勿与 MJX-Warp 训练窗口混算。32 个种子适合初筛，若差异很小应扩大样本。

## 从相机到动作

1. 用与原策略相同的 72 × 42 光轴深度图。对有效近距离像素两次拟合地面逆深度平面，剔除凸起后再估计支撑面和机身倾斜。从相邻像素支持的凸起中选出最多 8 个点，记录水平坐标和置信度。适用于静态、近水平的玩具场，不能直接用于台阶。
2. 10 Hz 写入新点，50 Hz 用本体 GRU 预测的平移和偏航增量把历史点变换到当前机身坐标，逐步降低旧观测权重。最近 384 帧约覆盖 38.4 秒。V25 按固定 3 个控制步补偿采集延迟，实际随机值在 2 到 6 步之间。缓慢回合、漂移、相机偏航和真实延迟变化都会带来误差。
3. 将点投到 18 × 18 局部网格。用局部卷积和原 Transformer 读出校准 9 × 9 占用概率。训练用仿真格子监督分类，正例权重 4，训练时对 logits 加 log(4) 校正阈值，总损失增加 0.2 倍分类损失。
4. 用测得的关节角和重力方向计算两只前脚和两只后轮的水平坐标。每个末端读取附近 7 × 5 的几何证据与占用概率，结合本体、步态相位、指令和腿编号，通过共享网络输出 3 维修正。足边无观测时该足修正为零。每维修正不超过 0.45 个归一化动作单位，仍受原动作与关节限幅。
5. 训练和推理的策略都不接收玩具真值、世界位姿或仿真采样的真实延迟。物理标签只用于奖励、Critic 和监督目标。采样时保存当步动作前的几何证据，PPO 重放时保持一致。新支路采用独立梯度裁剪，学习率为主干的 4 倍，策略 KL 仍按总动作检查。五点 paper 增加 23,597 个参数，约 0.34%，原 TXL 容量不变。

## 可复现实验

```bash
"$T1_PYTHON" tools/t1_toy_visibility.py
"$T1_PYTHON" tools/t1_toy_tracking.py
```

第一项检查 480 组带满强度 V25 随机化的静态单玩具和配对空场。在前向 0.65–1.20 m 的 279 组中，有 277 组首选点距真值中心小于 6 cm。空场有 3/480 帧误报。距离小于 0.65 m 时只有 65/110 组满足相同误差标准。

第二项用 6 个 L0 布局，固定平姿，以 0.25 m/s 前行 4.15 m，等 1 秒后倒退。用仿真延迟的 10 Hz 深度输入，按 50 Hz 统计近身 54 格的几何预测。下表使用人工运动增量，未使用已训练的里程计或策略。

| 几何输入 | 去程查准 / 召回 | 回程查准 / 召回 |
| --- | ---: | ---: |
| 仅保留最新帧 | 无预测 / 0% | 无预测 / 0% |
| 历史点和精确运动增量 | 93.6% / 84.8% | 94.2% / 79.6% |
| 历史点和带偏差的增量 | 87.6% / 82.1% | 84.3% / 64.9% |

带偏差的增量把有符号前向位移乘 1.02，并加入每秒 0.1° 的偏航漂移。最新帧基线只用于隔离累积历史点的作用，原 FMN 模型本身也有记忆。上述检查不评价闭环走路、训练成功率或实机性能。
