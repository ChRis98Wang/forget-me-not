# T1 玩具往返训练

**当前分支 `t1-toy-fmn`** 使用 [单一 FMN 策略记忆的玩具训练与评测](TOY_FMN.md)，入口 `./t1.sh toys-fmn`。下方为旧基线与其他任务说明。

`t1-toy-avoidance` 从 `isaaclab-3.1` 的 `051db6f` 分出。玩具五点航点和直接速度模式共用这套奖励与地形监督。原生 MuJoCo、MJX-Warp 和 Isaac Lab 的任务计算使用相同定义。楼梯和踏石沿用原目标。

## 用已有五点权重开始

建议先用原来的 MJX-Warp 引擎比较，保持 1,024 个环境、每轮 64 步、标称 0.20 m/s、自适应速度和 V25 随机化。新训练目录单独保存，原目录只读。以下示例假设旧五点任务在相邻的 `forget-me-not-challenges` 检出目录，训练解释器已配置。先按实际分配确认设备和旧检查点。

```bash
PT=../forget-me-not-challenges/runs/t1_toys_waypoint_1024/latest.pt
OUT=runs/t1_toys_avoidance_wp_1024
"$T1_PYTHON" - "$PT" <<'PY'
import sys, torch
c = torch.load(sys.argv[1], map_location="cpu", weights_only=True)
print(c["iteration"], c["profile"], c["env"]["terrain"], c["env"]["command_mode"])
assert c["profile"] == "paper" and c["env"]["terrain"] == "toys" and c["env"]["command_mode"] == "waypoint"
PY
```

首次启动用 `--init-from`。模型权重包括策略、价值网络、辅助头和动作分布参数。优化器、训练轮次、课程窗口和视觉扰动进度重新开始。旧日志最后一轮可能比最后一次存档更晚。

```bash
./t1.sh toys --waypoint --engine mjx-warp --profile paper \
  --init-from "$PT" --out "$OUT" --until 50000 \
  --dr-preset deploy --vision-dr v25 --camera tof_v25 \
  --speed .20 --adaptive-speed --num-envs 1024 --steps 64 \
  --batch-envs 32 --minibatches 8 --epochs 3 --replay packed \
  --lr 2e-5 --target-kl .015 --window 2048
```

确认新目录已有 `latest.pt` 后，按下面命令续训。检查点与配置记录 `toy_objective=footprint_v1`。对旧目标使用 `--resume` 或在旧目录自动续训会提示迁移，防止混合两套目标的曲线和优化器状态。

```bash
./t1.sh toys --waypoint --engine mjx-warp --out "$OUT" --resume "$OUT/latest.pt" --until 50000
```

如需独立从零训练，首次命令的 `toys --waypoint` 换为 `server --challenge toys --waypoint --fresh`，移除 `--init-from "$PT"` 并选择另一空目录。Lab 使用 [LAB31.md](LAB31.md) 的独立环境和 `./t1.sh lab toys --fresh --until 50000 --out runs/t1_lab31_toys_avoidance`。切换物理引擎或视觉劣化时单独标记实验。

## 为什么调整训练目标

旧高度标签在机身前后 48 cm 内每 12 cm 取一点。玩具平均长 7 cm、宽 5.8 cm，可能落在采样点之间。前视 ToF 还有近处盲区。以机身高 40 cm、姿态水平、固定 V25 外参为例，比较放入一个 70 × 58 × 46 mm 玩具前后的 72 × 42 深度输入。横向取五个位置，计数深度差超过 2 cm 的像素。

| 玩具中心相对机身的前向距离 | 50 cm | 65 cm | 80 cm | 100 cm | 120 cm |
| --- | ---: | ---: | ---: | ---: | ---: |
| 平均变化像素数 | 0 | 25.2 | 14.8 | 5.6 | 4.4 |

新标签覆盖机身后方 56 cm 到前方 130 cm，左右各 54 cm。沿机身朝向，近处六行长 16 cm，远处三行长 30 cm，每列宽 12 cm。将玩具投影到机身水平坐标系，用保守包围框与格子相交的最高顶面标注。俯视包围框会略微扩大斜向玩具的标签范围，物理碰撞和相机仍使用原始几何。回程机头仍朝前，网格不随速度反转。

用下方命令复现 20,000 组 L0 随机布局与位姿的成对检查，以及上表的静态相机测试。

```bash
"$T1_PYTHON" tools/t1_toy_coverage.py --samples 20000 --seed 17 --camera-check
```

| 统计量 | 旧点采样 | 新区域标签 |
| --- | ---: | ---: |
| 至少有一格玩具的位姿 | 4,561 / 20,000 | 15,835 / 20,000 |
| 玩具正格占比 | 0.323% | 4.056% |

上述数字只衡量标签与静态图像信号。随机位姿没有按真实轨迹加权，图像对照没有叠加噪声或延迟。成功率需要用真实训练和回放评估。

## 梯度、动作与奖励

- 保留 81 维高度头和每控制步的绝对高度损失。仅在 10 Hz 新帧上增加权重为 6 的相对高度损失。去除单帧公共高度误差，对玩具格与空地格分别取 Smooth L1 均值，再等权合并存在的两组。全空或全满时只用存在的组。监督梯度进入高度头、记忆网络和深度 CNN。独立里程计仍用原有监督。
- Critic 使用新高度标签。Actor 仍只接收深度、本体、指令、新帧标记和历史状态。玩具真值不会改写航点或进入控制器。保持步态时钟、IK、12 维残差动作和原网络参数规模。
- 每个低位足端按朝向估算占地范围，后轮区分长轴和窄边。沿当前阶段行进方向额外预判 12 cm，倒退时反向，等待时关闭预判。近距离扣分在 4.5 cm 内逐步增大，越过玩具顶部 1.2 cm 后清零。每只脚取最大风险，四足几何扣分合计小于 1.6 分/步。
- 首次接触额外扣 15 分，每个去抖事件扣 4 分，持续接触按峰值力另扣至多 2.25 分/步。全程无碰撞时，一次性正航点奖励额外加 75%，无碰撞完成额外加 64 分。发生过碰撞仍保留基础移动与到达奖励，鼓励走完回程。
- 保留大于 0.5 N 的接触判定。去程、等待和回程中只要发生过一次有效接触，本回合就失去严格成功资格。L0 仍为 4 个玩具，最高 96 个。两个连续完整课程窗口的无碰撞往返率均达到 65% 才晋级，每窗至少 2,048 个结束回合。

## 如何判断是否改善

视觉随机化在每个环境经历 30,000 个控制步后达到满强度，64 步采样约需 469 轮。比较同等级、同噪声强度下至少两个完整窗口的 `last_window_rate` 和 `last_window_arrival_rate`。重点看无碰撞往返率能否提高，同时监视到达率、超时、摔倒与步态。

| 新字段 | 含义 |
| --- | --- |
| `toy_first_out_wait_hits` / `toy_first_back_hits` | 本次采样中首次碰撞发生在去程含等待或回程的回合数，两者之和等于 `toy_first_hits`。包含尚未结束的回合，不能直接除以该轮结束回合数。 |
| `toy_map_precision` / `toy_map_recall` | 新帧上相对真值地面高出 12.5 mm 的预测格查准率和召回率。两项都要看。分母为零时记 0。 |
| `toy_map_positive_rate` / `toy_map_loss` | 新帧的玩具正格占比与相对高度辅助损失。 |
| `toy_lookahead_cost` / `toy_near_cost` / `toy_contact_cost` | 每控制步平均预判、近距离、真实接触扣分，按正数记录。 |
| `toy_clean_gate` | 每控制步平均无碰撞航点额外加分。 |

用同一份代码、固定 L0 和同一批种子回放两个检查点。以下示例在原生 MuJoCo 做确定性比较。评测时记录训练后端，并检查两份报告的相机、速度、域随机化与等待时间。切换过的 ToF 降采样也可能影响表现。

```bash
for name in baseline candidate; do
  file="$PT"
  if [ "$name" = candidate ]; then file="$OUT/latest.pt"; fi
  ./t1.sh eval --checkpoint "$file" --terrain toys --difficulty 0 \
    --episodes 32 --seed 2027 --camera tof_v25 --dr-preset deploy \
    --vision-dr v25 --vision-steps 30000 --output "$OUT/eval_$name.json"
done
```

比较报告的 `summary.clean_rate`、`arrival_rate`、`mean_toy_events` 与 `toy_back_events_per_return`。若回程首碰较多，可在相同种子下另跑 `--clear-return` 测试清空历史状态后的变化。该消融会同时清空里程计等状态，不能单独证明视觉记忆的因果作用。
