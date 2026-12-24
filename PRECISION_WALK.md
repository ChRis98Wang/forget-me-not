# T1 全向精准落足 · 单张 RTX 4090

`t1-fmn-precision-walk` 基于 `t1-toy-fmn` 的 `734202f`。新任务用 Isaac Lab 3.1 的 Newton MJWarp 和 PyTorch PPO。旧版往返仍使用 `lab toys-fmn`，输出和断点独立。

![L4 玩具场和组合几何](docs/t1_precision.svg)

## V6 · 从零训练落足风险模型，并把预测存入 FMN

V6 保留 V5 的显式地面评分、V4 奖励、65% 课程晋级条件、V25 增强 ToF 和 UWB 噪声与延迟。独立输出目录为 `runs/t1_lab31_precision-walk-v6`。训练成功率仍按航点段统计，双程无碰另测。

### 首次启动

在分配给这次实验的空闲 GPU 上执行。首次用空目录，从随机权重、L0、空记忆和新优化器开始。V6 禁用 `--init-from`，也拒绝从其他版本续训。前两条指令分别验证接口和实际规模，第三条沿用本次从零训练的存档。

```bash
./t1.sh lab smoke precision-walk-v6
./t1.sh lab precision-walk-v6 --fresh --start-level 0 --num-envs 256 --iterations 40 --timing-every 5
# 检查数值重置、有效更新、吞吐、整卡峰值估算及各风险指标之后
./t1.sh lab precision-walk-v6 --until 50000
```

新任务默认 paper 网络、256 环境 × 64 拍、4 epochs × 2 minibatches、基础学习率 3e-5、软预算 20 GiB。记录 `device_sample_max_mib`、`device_peak_estimate_mib`、`ppo_steps` 及 OOM 重试。风险数据使每个记忆槽增加 200 个 FP32 存储字，256 路 × 200 槽约增加 39.1 MiB。连同 V5 的地图和质量分合计约 76.8 MiB。13 个新帧时 V6 追加的概率采样缓存约 10 MiB。以上数量不含网络、优化器、仿真和临时缓冲区，整卡占用以实测为准。

### 三类预测和标签

| 预测 | 每个新帧输出 | 训练时如何判断 |
|---|---:|---|
| 候选位置与玩具重叠 | 4 × 7 × 7 | 给定足轮中心落在该位置时，平面包围框的净空 d ≤ 0 |
| 候选位置净空不足 1 cm | 4 × 7 × 7 | d < 0.01 m，包含上面的重叠事件 |
| 未来 200 ms 发生足轮接触 | 4 | 从收到图像并发出动作的这一拍起，在连续 10 拍内，该足轮与玩具的物理接触力曾超过 0.5 N |

前两个量针对假设的落足位置。后一个量针对当前策略和步态产生的实际运动，每足轮各给出一个预测。小腿和机身碰撞影响无碰成功率，单独的足轮物理事件标签只统计对应的足或轮。重复接触在同一窗口只计一次。物理重置前后不能拼成一个窗口，训练采样末尾不足十拍及包含数值故障的窗口排除。最后一拍为正常终止时保留其接触。航点切换可正常延续窗口。

- **几何头**。每次新帧使用 CNN、3×9 高度和由历史 ToF 读出的 196 个有符号分数。全局 MLP 学习不同足轮和位置的差异，两层 3×3 卷积在每个足轮附近提取局部形状。每个点分成重叠、近失和净空达标三种互斥情况。对三个 logits 做 softmax，取第一项和前两项之和得到嵌套概率，确保重叠概率不超过净空不足概率。
- **接触头**。几何概率、视觉特征、本体含步态相位及五维航点输入独立 MLP，四个 sigmoid 给出四个时间窗风险。接触力、真实几何、真实位姿都只在训练和离线评分中使用。各帧预测会随策略变化，需重新验证校准。
- **记忆与动作**。先读旧槽再写新槽。把当前两张概率图、空间对齐的历史概率、有效掩码和本次四个接触预测压成 64 维，送入 FMN 的 token 编码器及动作残差分支。每个槽另存 196 对量化概率和四个接触预测。经过 40 近期槽和 160 长期槽时，风险与相应 token、姿态标签和 V5 地面图同步迁移和清除。
- **历史回查**。用机身 GRU 的相对位姿把查询点变换至旧足轮网格。每个足轮最多读取 4 张重叠视图，考虑空间距离、证据支持和年龄。超过 320 帧或方向不兼容的滚轮视图排除。缺少对应历史用 −1 和独立掩码表示。旧的运动接触预测保留在当时的 token 和对应槽位，仅重投影地形概率。预测头不读取自己过去输出的概率，减少循环强化错误。
- **优化**。原有损失加 0.2 倍未加权三分类交叉熵和 0.1 倍接触二分类交叉熵。概率头使用监督参数组的 0.001 学习率，送入策略前截断概率分支的梯度。PPO 可训练风险嵌入及共享 CNN。重放时重用采样时的历史读数和选槽记录，重新计算当前预测。监控按更新前实际采样的概率打分。

### 复查和消融

```bash
# 仅用 CPU 训练几何头的小实验，不写策略存档
./t1.sh lab probe-risk --frames 256 --steps 400 --seed 42 --error-cm 2
RUN=runs/t1_lab31_precision-walk-v6
./t1.sh lab export-precision "$RUN/latest.pt" --out actor-v6.pt
./t1.sh lab play-precision actor-v6.pt --level 4 --round-trip --distance 2.6 --video v6.mp4 --data v6.npz
for mode in full current off; do
  ./t1.sh lab eval-precision actor-v6.pt --level 4 --round-trip --distance 2.6 \
    --directions 0 --seeds 8 --risk-mode "$mode"
done
```

- `full` 使用所有输入。`current` 只屏蔽旧概率图的空间回查，FMN 内部仍可读到过去的 token。`off` 将整个 64 维风险嵌入置零，保留 V5 地面记忆。三种模式使用同一导出文件、场景和种子。比较去程首碰、返程首碰、整趟无碰、摔倒和超时。原生 MuJoCo 离线评测还按足轮逐拍记录实际玩具接触，单独统计完整时间窗的概率质量。
- Play 并排显示本次概率与历史回查结果，白框标出标称中心，灰色代表无历史。NPZ 通过 `frame_index` 对应到控制拍。`risk_probability` 与 `risk_memory` 维度为帧 × 4 × 7 × 7 × 2，末维依次为重叠、净空不足。`contact_probability` 为帧 × 4，顺序 FL、FR、RL、RR。输出为未校准估计，不能用作直接上机的安全保证。
- 监控同时检查 `collision_prevalence`、`collision_mean_prob`、`collision_brier`、`collision_ece`、`risk_memory_coverage`、`risk_memory_brier` 以及 `contact200_positives`、`contact200_candidates` 和 `contact200_brier`。Brier 为概率与二元标签之间的均方误差，越低越好。监控的技能分数以同一窗口正例比例为恒定预测基线，正值说明优于该基线。确认有足够正例，再看概率质量。
- 几何头 CPU 实验使用相互独立的两组 L4 场景，各 256 帧。将一帧 ToF 地面图压缩入库，虚拟前移 0.8 m，给位姿标签加入方向随机、长度 2 cm 的平移误差，查询时遮掉当前图像。单独训练几何头 400 步后，测试集 50,176 个相关候选的重叠 Brier 由 0.1091 降至 0.0610，十档 ECE 为 0.0284。测试集几何重叠比例 11.81%，平均预测 11.48%。这个实验不验证历史概率图的额外收益、真实接触预测、闭环成功率或真机表现。

## V5 · 显式记住足轮可落区域

`precision-walk-v5` 沿用 V4 的奖励、课程、65% 晋级条件、五维局部航点、UWB 噪声和延迟。新增可检查的 ToF 落足分数，让策略在遮挡后还能读到曾经看清的地面。保持独立训练目录。V4 与 V5 都按**航点段**统计训练成功，整趟无碰要用双程评测单独计算。

### 从 V4 的 L1 迁移

先在已分配的空闲卡上检查负载。为了复现对照，记录迁移所用的 V4 轮次并保留那份权重。V5 从第 1 轮开始，重新初始化优化器、课程窗口、环境和视觉扰动进度。首次迁移时保留 V4 的运动策略、里程计、Critic 和两个辅助头，将两个 Actor 编码器里新增的 196 列置零。旧权重不能直接跨版本续训。

```bash
./t1.sh lab smoke precision-walk-v5
./t1.sh lab precision-walk-v5 --init-from runs/t1_lab31_precision-walk-v4/latest.pt \
  --start-level 1 --num-envs 256 --lr 0.00003 --iterations 40 --timing-every 5
# 核对实际显存、有效更新、吞吐与数值重置后，同目录续训
./t1.sh lab precision-walk-v5 --until 50000
```

启动行应显示 `V5 ToF foothold memory`、`omni_footprint_v4`、256 × 64、PPO 4 × 2。检查 `training.foothold_memory=true`。全新训练可改用 `--fresh` 并去掉迁移与起始等级参数，从 L0 开始。CUDA 仍使用 20 GiB 软预算。新增的 256 × 200 × 193 个 float32 存储字约占 37.7 MiB，另有每路 24 个里程计历史值。每路每轮 13 次新帧时，PPO 缓存的 196 维分数约占 2.49 MiB。以上为张量大小，整卡峰值还取决于仿真、激活与临时缓冲区，需检查 `device_sample_max_mib`、`device_peak_estimate_mib` 和 OOM 重试。

### 一块地面如何进出记忆

1. **建图**。10 Hz 的 72×42 光轴深度共用 V4 的地面拟合。先利用曝光与接收时间差，按 20 ms 取整，结合 GRU 的相对位移和偏航把点云变换到接收时刻。最多回看 8 个控制拍，更老的新帧不写有效落足证据。V4 的 3×9 高度输入保持原样。上机需要同一时钟下的原始曝光时间戳。V25 模拟延迟为 2–6 拍，冻结帧、外参偏差和里程计漂移仍可能使对齐失准。
2. **评分**。在前方 0.56–1.04 m、横向 ±0.48 m 建两张 12×24 地图，间距 4 cm。前足和后轮分别考虑接触范围和 1 cm 净空。中心有地面回波且邻域覆盖至少一半才可能得正分，滚轮还要求前后有支持。凸起得负分，缺测为零。分数范围为 [−1, 1]，表示观测依据的强弱，无法证明运动学可达、摆腿全程安全或真实地面承载能力。
3. **保留**。每个 FMN 槽位随 token 保存两张有符号 8 位地图和质量分。40 帧近期队列先入先出，160 个长期槽优先填空。填满后，离队帧与可替换的旧帧按 `A/(1+A) + 0.45 Q` 比较，A 为原有衰减累计注意力。Q 将可落区与障碍同时清晰的视图排在单一平地之前，半衰期 200 帧。对距离小于 8 cm、方向相差约 10° 以内的已保留视图，扣除其中最高质量的 85%，最低为零。此修正只用于新候选竞争，不改注意力 logits，也不把加分累加回 A。
4. **读取**。只查此前已入库的帧。对每个前足和后轮，以标称位置为中心，在前后、左右各 ±6 cm 范围每 2 cm 取点，共 4 × 7 × 7。用本体 GRU 更新的相对位姿反投到每个足轮最多 8 张匹配视图，按 160 帧半衰期衰减。后轮还要求滚动轴方向相差约 15° 以内。任一强风险证据达到 0.20 时否决该点。分数输入 FMN 与当前动作两个分支，50 Hz 控制在新帧间保持。2 cm 是查询间距，原始地面图仍为 4 cm。
5. **训练与部署**。Actor 只使用本体、ToF 及其时戳、局部航点。PPO 重放复用采样时记录的分数与槽位选择，不反复重建地图。真值净空只用于训练监督和诊断。最高分点是供策略参考的候选，动作仍由网络决定。普通航点切换保持记忆，物理重置只清对应环境。此方法依赖局部平地模型，适用范围限于当前平地玩具任务。

### 验证落足分数和长期筛选

```bash
RUN=runs/t1_lab31_precision-walk-v5
./t1.sh lab play-precision "$RUN/latest.pt" --level 1 --round-trip --distance 2.6 --video v5.mp4 --data v5.npz
./t1.sh lab export-precision "$RUN/latest.pt" --out actor-v5.pt
for mode in full attention off; do
  ./t1.sh lab eval-precision actor-v5.pt --level 1 --round-trip --distance 2.6 \
    --directions 0 --seeds 8 --foothold-mode "$mode"
done
```

- Play 同步显示航点、ToF 和四张分数图。上方为机身前方，左侧为机身左侧，绿色为有地面支持，橙色为风险，灰色为未知。仅当最高分超过 0.25 才画白框，同分优先靠近标称位置。NPZ 用 `foothold_scores[frame_index]` 取每个控制拍对应的输入，维度顺序为帧、足轮、前后、左右。
- 监控器按新帧汇总分子和分母。已知覆盖率统计绝对分数超过 0.05 的候选。候选达标率和首选达标率只统计分数超过 0.25 且被推荐的点，达标要求净空至少 1 cm。危险点召回统计所有不足 1 cm 的点中分数低于 −0.20 的比例。一起检查覆盖率和推荐数，避免过多弃选时高估效果。
- 固定同一导出文件、种子和等级。full 启用评分和保留，attention 只去掉保留加分，off 再将 196 维分数置零，保留 CNN 与 V4 高度输入。对比严格双程无碰率、首次碰撞方向、摔倒和超时。只有收到超过 200 帧后才发生满库竞争，检查 `trials_after_fill` 与 `frames_after_fill`。短于约 20 秒的试验无法区分两种筛选方式。相同权重的遮蔽试验衡量策略依赖，判断训练增益还要在相同样本预算下与 V4 独立对照。

### 静态复查 · L4

使用 `test_foothold_scores.recall_l4(count=256, seed=20)`。把一帧增强 V25 地图压缩入库，虚拟前移 0.63 m 查询前足、0.99 m 查询后轮。每档非零误差分别沿 ±X、±Y 平移位姿标签，汇总四次计数。由场景几何独立检查净空。

| 标签偏差 | 前足候选达标率 | 后轮候选达标率 | 前足危险点召回 | 后轮危险点召回 |
|---|---:|---:|---:|---:|
| 0 cm | 99.93% | 98.16% | 97.18% | 92.33% |
| 2 cm | 99.74% | 97.71% | 95.39% | 90.65% |
| 5 cm | 98.38% | 95.50% | 82.95% | 82.66% |

2 cm 档中前足、后轮超过推荐阈值的候选分别占 75.61%、68.03%。帧内各点相关。该检查只覆盖单张静态图的打分、压缩和坐标回查，未包含动态时间误差、实际 GRU 漂移、多帧融合、闭环运动或真机试验。

## V4 · 遇到玩具时调整落脚，回程保留记忆

V4 单独使用 `omni_footprint_v4`，输出到 `runs/t1_lab31_precision-walk-v4`。首次建议从 L0 随机初始化。先确认选中的 GPU 空闲。以下沿用 256 环境便于比较，每轮 16,384 个样本。省略 `--num-envs` 时新任务默认为 512。训练、回放和导出均保留五维局部航点接口。

```bash
./t1.sh lab smoke precision-walk-v4
./t1.sh lab precision-walk-v4 --fresh --num-envs 256 --iterations 40 --timing-every 5
# 检查有效更新、显存和数值重置后，在同一目录继续到第 50000 轮。
./t1.sh lab precision-walk-v4 --until 50000
```

- 预检应显示 `V4 ToF 3x9`、`omni_footprint_v4`、L0 和 2 个折算玩具。CUDA 默认整卡软预算 20 GiB。预算约束与测量局限见下文。正式规模用每秒样本数、实际 PPO 更新数、首微批 KL、OOM 重试和峰值估算一起验收。短测不能证明整卡峰值。
- 迁移旧版 FMN 时，在独立目录用 `--init-from PATH/latest.pt --out runs/v4_transfer` 替代 `--fresh`。保留运动策略和里程计，新增输入列置零，重建 Critic、占用和足轮净空辅助头，重新开始课程与优化器。旧存档不能直接跨版本续训。V4 续训恢复四组 Adam 状态。
- 训练统计单位是一个航点段。距离阈值 16 cm，超过 0.5 N 的接触或接触事件都会使本段失败。至少 2,048 段一窗，连续两窗严格无碰成功率均达到 65% 才晋级。整条路径的双程成绩另用 `--round-trip` 评测。

### 感知与训练路径

V25 原始 288×190 轴向深度在 10 Hz 压缩为 72×42。用同一帧拟合局部地面逆深度平面，将相对地面的凸起聚合到机身前方 0.40–1.30 m、左右各 0.54 m 的 3×9 网格。每格为 30×12 cm，最高值截断在 8 cm。无效、不可见、地面拟合不可靠时输出零。零值不能当作地面一定可踩。局部平地假设只适用于此玩具任务。

- 每帧 27 个高度除以 4 cm，与 64 维 CNN 特征拼接，进入 FMN 记忆和当前动作分支。50 Hz 控制在两次曝光之间沿用上一帧。PPO 只缓存确定性的网格，CNN 与记忆仍参与反向传播。256 环境、64 步、每环境 13 帧时网格约占 0.34 MiB，提前重置可能多采帧。
- 占用与足轮净空两个辅助头共用独立 Adam 参数组，学习率为 0.001，单独裁剪。共享网络仍受 PPO 自适应学习率和 KL 拒绝控制。所有更新组一起接受或拒绝。
- Actor 依赖实测 ToF、本体和局部航点。接触、场景几何、真实位姿和辅助标签仅供仿真监督或计分。继承 V3 的 10 Hz UWB、每包 40–100 ms 延迟、偏置与测量噪声，机载接口使用传感器原始时间戳。部署还需按实际标定验证时延、外参和停车保护。

### 场景和计分

| 变化 | 何时有效 | 验证指标 |
|---|---|---|
| 前足改落点练习 | L0–L3 只在物理重置时，把一个完整低玩具移动到约 0.65–0.85 m 的前足轨迹旁。一次批量重置至多一半，找不到合适位置则保留随机场。L4–L9 原场景不变 | `practice_wins / practice_segments` |
| 记忆回走 | L2、L3 的合格可见去程分别以 25%、40% 概率保持航向倒走。目的地取起始 UWB 定位或上一任务航点。不中断记忆、不连续折返 | `return_wins / return_segments` |
| 安全调整 | 在相同机身位姿下比较标称步态与实际足轮净空。只有标称落点受威胁且实际落脚安全才追加奖励。前足落地每只最多 +0.75，后轮需支撑、扫掠安全且有新进度，每轮每拍最多 +0.15 | `toy_adjustment`、每百次不安全落足、每十米后轮碰撞 |
| 接触和恢复 | 本段首碰额外 −2.5。污染段失去普通 +1.5 和无碰 +6。连续推进到新的最小距离累计 6 cm 后恢复局部无碰推进奖励。再次接触重新计距离 | `toy_contact_cost`、`toy_clean_progress`、首次接触部位 |
| 抢速与碎步 | 近障时平面速度超过目标 0.03 m/s 的部分按平方扣分，最多 −0.55。目标速度高于 0.12 m/s 时，前足两次落地之间新进度不足 1.25 cm，每只扣 0.35 | `toy_rush_cost`、`toy_shuffle_cost` |

### 复现与验收

```bash
RUN=runs/t1_lab31_precision-walk-v4
./t1.sh lab probe-precision --profile small --steps 1200 --frames 256
./t1.sh lab audit-precision "$RUN/latest.pt" --level 4 --seeds 4
./t1.sh lab eval-precision "$RUN/latest.pt" --level 4 --round-trip --seeds 16 --directions 0 45 -45 --distance 1.5
./t1.sh lab play-precision "$RUN/latest.pt" --level 4 --round-trip --video v4.mp4 --data v4.npz
./t1.sh lab export-precision "$RUN/latest.pt" --out actor-v4.pt
```

1. `probe-precision` 固定随机 CNN、零本体与航点、空历史，比较旧学习率、仅调解码头、再加网格。每次用 256 张 L4 图训练，另用 256 张独立图计算 AP 和 0.5 阈值召回。这里只测单帧可学习性。动态延迟、遮挡记忆与闭环行走要另外评测。
2. `audit-precision` 先读存档奖励版本、UWB 与空间输入配置。在同一条原策略轨迹上给影子策略全远距图，比较关节目标差异。影子不驱动机器人。选择训练存档可以同时输出前方占用 AP，纯 Actor 导出已剥离该头。
3. `eval-precision --round-trip` 在同一场地上去程到点再保持航向返回，原地换目标，延续接触计数、UWB、相机和记忆。返程航点来自起始定位，最终误差按真实起点评分。分母包含去程失败，任意一程碰撞整趟失败。对照组固定等级、速度上限、种子、方向与距离。加 `--depth-mode far` 可测去掉视觉后闭环成功率的变化。离线环境使用原生 MuJoCo，与训练后端有差异。
4. Play 可加 `--live`。NPZ 中 `returning` 标记控制拍所属方向，`frame_index` 对应 10 Hz 的 `raw_m`、`depth_m` 和 V4 的 `front_relief_m`。画面显示的网格取自 Actor 当拍缓存。监控器的 `tof_relief_*` 是几何前端指标，和学习得到的占用头指标分开看。

## V3 · 按实测定位包生成航点

V3 对应 `omni_footprint_v3`，默认写入 `runs/t1_lab31_precision-walk-v3`。V2 的训练和归档入口保持独立。以下命令在仓库根目录执行，先分配一张空闲卡并完成 Lab 安装。已有训练无需停止。

```bash
./t1.sh lab smoke precision-walk-v3
# 首次迁移，读取 V2 模型权重。V3 目录应为空，优化器、课程与计数重新开始。
./t1.sh lab precision-walk-v3 --init-from runs/t1_lab31_precision-walk-v2/latest.pt --until 50000
# 后续从 V3 自己的 latest.pt 续训，不再传 --init-from。
./t1.sh lab precision-walk-v3 --until 50000
```

从零起训时把首次迁移命令中的 `--init-from …/latest.pt` 换成 `--fresh`。默认 paper、512 环境 × 64 步、4 epochs × 2 minibatches、KL 目标 0.015 和 20 GiB 整卡软预算，显存紧张时可在新实验用 `--num-envs 256`。迁移初始学习率 2e-5，从零为 3e-5。切换任务版本不能用 `--resume`。

### 课程和奖励

每个统计段对应一个全向航点。到达半径为 16 cm，沿途任意部位触碰玩具超过 0.5 N 都失去该段无碰资格。每窗至少 2,048 段，连续两窗无碰通过率 ≥65% 才升级，连续两窗低于 20% 时降一级。V3 从 L0 开始，L4–L9 与 V2 共用地图密度和速度表。跨版本比较固定 L4、相同种子、距离与方位，另报检查点自身的速度上限。

| 级别 | 折算玩具数 | 距离 m | 相对机头方向 | 参考速度上限 m/s |
|---|---:|---:|---:|---:|
| L0 | 2 | 0.8–1.2 | 正前方 | 0.20 |
| L1 | 4 | 1.0–1.5 | ±30° | 0.22 |
| L2 | 8 | 1.0–2.0 | ±60° | 0.25 |
| L3 | 12 | 1.0–2.5 | ±90° | 0.30 |
| L4 | 16 | 1.0–4.6 | 全向 | 0.35 |

- 碰撞当拍撤销推进、平移跟踪、落足和普通到达加分，持续接触每拍至少扣 1.35。脱离接触后可重新获得局部奖励，整段无碰额外 +6 只发给严格达标段。固定状态下的 40 N 持续擦碰单步奖励从 +2.529 降至 −1.046。这个反事实单元测试只验证奖励排序。
- 无障碍推进上限仍为 1.50，其中 0.55 按无碰新进度和近障程度分配。近障允许最多 10 拍短时减速调整，靠新的最小目标距离恢复额度。前脚有效安全落地加分乘 1.5。预判用足轮与基座速度做 120 ms 分段扫掠，支撑或接触的脚不享受摆腿高度减免。
- GAE λ 从 0.70 调到 0.90。新鲜 ToF 帧保留原占用分类损失，另加权重 0.1 的局部对比损失。近身 54 格和前方 27 格各自减去平均 logit，在同时含有玩具和空地时均衡两类梯度。看板同时记录标签正格、预测正格、查准率、召回率、前足／后轮／机身首次接触。多个部位同拍首碰可以重叠。

### UWB 时间线与输入边界

仿真默认 UWB 10 Hz，每包独立选 40、60、80 或 100 ms 传输延迟，50 Hz 控制拍保持最后收到的世界系 XY。叠加每轴每次环境重置固定的 ±2 cm 均匀偏差和每包独立的 1.5 cm 标准差高斯噪声，噪声截断在 ±4.5 cm。两次到包之间的数据年龄可达 180 ms。起步假定已有静止历史包，切换航点时定位和记忆连续。航向由当前机载估计提供，仿真加入 ±0.015 rad 固定偏差。单点 UWB 不提供航向。这些为待实测标定的假设，未覆盖长时间遮挡和非视距跳变。

Actor 只读 ToF、本体和五维局部航点。真实基座位姿、足轮净空、碰撞、地形以及 UWB 误差均留在仿真侧。仿真用真实距离计分并触发换点，实机导航端根据定位估计决定换点。机载接口保留已收到的定位，使用当前航向旋转 XY，按绝对时限重算剩余时间。应先做时钟同步、基站地图对齐和天线到机身中心的杆臂补偿。实机数据不重复加扰动。

### 导出和配对检查

```bash
ckpt=runs/t1_lab31_precision-walk-v3/latest.pt
./t1.sh lab export-precision "$ckpt" --out t1_v3_actor.pt
./t1.sh lab play-precision t1_v3_actor.pt --directions 0 90 180 -90 --video v3.mp4 --data v3.npz
./t1.sh lab eval-precision t1_v3_actor.pt --level 4 --seeds 16 --localization uwb --depth-mode normal
./t1.sh lab eval-precision t1_v3_actor.pt --level 4 --seeds 16 --localization ideal --depth-mode normal
./t1.sh lab eval-precision t1_v3_actor.pt --level 4 --seeds 16 --localization uwb --depth-mode far
```

导出为本仓库 PyTorch 推理检查点，移除 Critic、玩具占用和净空头、优化器与训练状态。保留严格加载所需的 Actor 内置解码器和 log_std。导出前检查有限性，回读校验后写入新路径，拒绝覆盖。V3 的 Play 默认模拟 UWB，NPZ 增加 `uwb_xy`、`heading_estimate`、`uwb_time_s`、`uwb_age_ms` 和 `uwb_error_mm`。用 `ideal` 单独关闭定位扰动，或用 `far` 保留相机时序而把深度替换为无回波。分别核对无碰通过率、首碰部位、前足危险落地和每 10 m 后轮碰撞。L0 的通过率不能直接与 L4 对比。

### 机载调用

```python
from forget_me_not.t1.uwb import UWBController

policy = UWBController("t1_v3_actor.pt", device="cpu", uwb_timeout_s=0.25)

# 每 20 ms 调用一次。新包送入一次，没有新包就省略该组参数。
def control_tick(now, imu, joints, goal, fix=None, tof=None):
    packets = {}
    if fix is not None:
        packets.update(uwb_xy=fix.base_xy_m, uwb_time_s=fix.capture_s)
    if tof is not None:
        packets.update(depth_m=tof.z_m, depth_time_s=tof.exposure_s)
    return policy.step(time_s=now, yaw=imu.yaw_rad, goal_xy=goal.xy_m,
                       goal_yaw=goal.yaw_rad, remaining_s=max(0., goal.deadline_s-now),
                       omega=imu.gyro_rad_s, gravity=imu.projected_gravity,
                       q=joints.q_rad, qd=joints.qd_rad_s, **packets)
```

首拍要有有效 UWB 和 ToF。时间戳统一用单调秒，使用采样时间，禁止给旧数据重打时间戳。ToF 为 190 行 × 288 列光轴 Z 深度，单位米。重力为机体系单位投影，关节输入与输出按 `gait.MOTORS` 排列，输出为 12 个绝对目标角（rad）。定位超过 250 ms、乱序或未来包、相机超时、非法控制周期或非有限动作都会导致异常并锁定输出。上层必须捕获异常，切入机载独立停车逻辑并清空队列，排障后显式调用 `policy.reset()` 并重新提供首帧。接口不驱动电机，无法自行制动。上机前验证实测包龄、时间同步、控制周期、限位、增益、看门狗与急停。

## V2 改动

新入口 `./t1.sh lab precision-walk-v2` 使用独立目录，固定 `omni_footprint_v2`，显存预算可调低至 1 GiB 以上。原入口 `./t1.sh lab precision-walk` 保留，旧版 `omni_footprint_v1` 续训沿用原奖励和课程。要保留旧权重并切换到 V2，用 `--init-from runs/t1_lab31_precision-walk/latest.pt --out runs/omni_v2` 新建实验。要用当前代码做 V1 对照，用原入口、独立空目录和 `--no-walk-reward-v2`。

- **抑制停滞和反复前后挪动。** 平移指令从 0.04 增至 0.12 m/s 时逐渐启用进度约束。每拍新进度少于期望位移的 30% 时，平移跟踪奖励随之降低。保留接近目标的带符号速度项，给转向时的低速过渡留出空间。
- **区分越过和踩到。** 仅对计划摆动、无支撑接触且未碰玩具的脚，按脚底相对各个玩具部件的垂直余量调整当前近障扣分。处在玩具正上方时，垂直间隙为 0、6、12 mm 对应最高扣分 0.28、0.14、0。落地水平间隙、120 ms 预判、500 Hz 实际碰撞和无碰通过判据不变。
- **保留训练强度。** 采样时仅搬移 40 个近期槽位和被替换的长期槽位，长期记忆仍保留 160 槽。净空监督在新帧按地形单元筛选。Lab CUDA 上每条轨迹的 GAE 递推合并到一次 Warp 调用，PPO 将 KL 和三组梯度范数一起回传检查，仍然逐组裁剪。

## V2 本地训练

在 Linux x86_64 项目根目录使用专用环境。若已有同版本环境，设置 `T1_LAB31_VENV` 为其绝对目录。检查分配的物理卡及剩余显存，单张 4090 通常只暴露 0。已有训练保持运行。

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
./t1.sh lab doctor
# 仅首次安装，已有同版本环境可跳过
./t1.sh lab install
./t1.sh lab smoke precision-walk-v2
./t1.sh lab precision-walk-v2 --fresh --iterations 40 --timing-every 5
./t1.sh lab precision-walk-v2 --until 50000 --timing-every 20
```

若预检提示 experimental-580，按 [Lab 安装说明](LAB31.md) 核对驱动并用 `./t1.sh lab install --experimental-580` 做兼容性测试。没有实测过的驱动组合要先通过 probe 和 smoke。

- 从零起训会在空目录 `runs/t1_lab31_precision-walk-v2` 写入检查点。首次 40 轮也是正式数据。最后一条命令自动从同目录 latest.pt 累计到 50,000 轮。已有存档时跳过 --fresh。
- 默认为 paper、512 环境 × 64 步、4 epochs × 2 minibatches、学习率 3e-5，Actor 起始 3e-6，目标 KL 0.015。保留 20 GiB 软预算、自动微批、KV 缓存与 KL 保护。预算包含其他进程估算占用，不能保证整卡峰值。
- 默认每轮 32,768 样本。要同原 65,536 样本口径比较，在独立空目录设置 `--num-envs 1024 --steps 64 --out runs/omni_1024`。记录热身后 wall_iteration_s、samples_per_s、ppo_steps、kl_stop、device_used_mib 和 numeric_reset。2 秒一轮尚无 4090 实测。早停只做了一次更新的耗时应单列。
- 可以用 `--init-from /path/to/fmn_v3.pt --out runs/omni_transfer` 迁移相同规模的往返 FMN 权重，去掉 --fresh。新增净空头随机初始化，课程和优化器从头开始。往返旧存档不能用 --resume 切任务。
- 如需下降显存，在另一个空目录用 `--num-envs 256 --cuda-budget-gib 16`。先确认所在 GPU 未被其他任务占用。

## 20 GiB 显存与吞吐验收

`--cuda-budget-gib 20` 将整卡预算设为 20,480 MiB。设备容量较小时，预算自动取较小值。采样和 PPO 前，先扣除非 Torch 占用，再扣除 1 GiB 余量，最后对 Torch 原生分配器设限。换阶段时若整卡已超预算，会尝试回收空闲缓存。复查仍超限则停止进入下一阶段，尝试保存上一轮已完成的更新。Newton、Warp 或其他进程的瞬时增长仍可能超出预算。

| 检查项 | 读法 |
|---|---|
| `device_sample_max_mib` | 采样前、PPO 前、更新后整卡用量的最大值。不能覆盖采样间隔内的所有峰值。 |
| `device_peak_estimate_mib` | 各阶段 Torch 保留内存峰值加同期边界非 Torch 最大占用，再与整卡采样最大值取大值。两者未必同一时刻到峰。 |
| `budget_exceeded` / `budget_risk` | 分别标记整卡采样超限和估算超限。窗口里显示各自的轮数。 |
| `rollout_kv_mib` | 512 环境时两套缓存合计约 2,418 MiB。余量不足时可只保留 Critic 的约 1,209 MiB，或两套都关闭。 |
| `budget_downshift` / `batch_retries` | 分别表示预计放不下时主动调小微批，以及实际分配失败后的重试次数。微批只拆环境，保留完整 64 步反传。 |

默认配置用看板「20 GiB · 32,768 步 × 8 次更新」核对。仅统计每次启动首轮和微批选档之后的稳定轮。合格轮须完成 8 次更新、没有 KL 早停、没有数值或 EPA 重置，整卡采样和估算均在预算内。有效吞吐等于合格轮样本总数除以所有可核验稳定轮的总耗时，包含存档用时和未合格轮的时间。观察至少 20 个稳定轮，比较同等级下的无碰通过率、视场外通过率、每百次前脚不安全落地和每 10 m 后轮碰撞。小规模 smoke 只验证运行链路。

### 本地单线程 CPU 对照

以下为开发机上单个模块的耗时中位数，基线为 `5af9e42`。各行的环境数和工作量不同，不能相加或外推为 GPU 上的整轮加速比。正式训练仍需验证峰值、吞吐和成功率。

| 模块和输入 | 原版 ms | V2 ms |
|---|---:|---:|
| Actor 采样，128 环境中 32 个新帧 | 55.18 | 27.73 |
| Critic 采样，同上 | 50.75 | 20.13 |
| L4 净空标签，512 环境中 102 个新帧 | 11.22 | 1.56 |
| L9 净空标签，同上 | 15.04 | 2.03 |
| GAE，64 步 × 512 环境 | 0.350 | 0.096 |

Actor 和 Critic 使用 paper 模型与满记忆，预热两次后各取十次，交替运行两个版本。32 帧和 128 帧对照中，离散槽位选择一致，动作最大绝对误差小于 5×10⁻⁹。净空使用同一地图和位姿，预热后各取九次，输出一致。GAE 用 Warp CPU 后端直接校验 GPU 路径使用的内核，结果与 Torch 递推一致。

## 航点、步态和感知

L4–L9 每段是一个 1.0–4.6 m 的平面目标，75% 的方向在整圆均匀采样，25% 在机头 ±0.45 rad 内。朝向可维持原方向、对齐行进方向或独立随机。无需目标在 FOV 内，进入半径 16 cm 时直接换点，朝向跟踪单独计分。没有折返要求、平台等待或世界 Y 轴边界。正常换点时不清空步态、GAE、视觉历史、Actor 或 Critic 记忆。摔倒、超时、与目标距离比起点再远 1.25 m 时失败并重置。课程切换后，旧场地走完当前段再重置，旧结果不计入新级别。

策略只接收前向 ToF、本体和五维局部航点 `[x_h, y_h, sin(Δψ), cos(Δψ), T_remain]`。真机调用方每 20 ms 从定位和目标生成命令。距离超过 5 m 时控制器沿原方向投影到 5 m，按比例缩放预留 2 秒以外的行进时间。训练时初始时间为距离除以期望平移速度，再加 2 秒。五维指令生成全向速度参考，髋侧摆与矢状面 IK 同时补偿转动。切换方向时限制速度向量变化，12 个关节仍由步态参考加策略残差控制。上限 1 m/s 指参考速度，实际能否达到须分方向验证。

FMN 的视觉、本体与指令融合进记忆，里程计 GRU 和带位姿偏置的 Transformer-XL 保留。训练期在相机新帧的 Transformer 输出上加 4 × 7 × 7 净空回归，间距 2 cm，中心在各足轮名义位置，预测范围 ±6 cm。标签为保守水平包络的有符号间隙，损失系数 0.1。原 81 格高度和占用辅助任务保留。真实地形、接触、净空和世界位姿不进入部署策略。无教师。

## 几何与奖励

- 地图以 7.8 × 7.8 m 为周期，双轴循环。场景由 12 × 12 个随机单元组成。10 类几何包含 8 类组合体，尺寸、轴交换、镜像和高度随机。玩具是固定块体，不模拟被推走、弹性变形或任意角连续旋转。出生点预留净空。
- ToF 光线和监督读取同一张地图。物理仿真只保留周围 3 × 3 单元的 180 个形状槽。复合件共用碰撞编号，跨格只清理被回收的槽。玩具任意部位碰撞超过 0.5 N 会使当前段失去无碰通过资格，不会提前终止整条路线。
- 进度按到目标距离的历史最小值计算。另计带符号的接近速度、平移和转向跟踪、步态、动作平滑及稳定。清洁通过额外 +6，普通通过 +1.5（V3 当拍碰撞则取消），失败 −8。前脚须卸载至少两拍再落地，净空至少 1 cm 且上次触地以来有 2.5 cm 新进度才奖励。后轮持续计接触起始，500 Hz 全身接触都会判碰，另有近距离和 120 ms 运动预判扣分。
- 下表为折算密度，每 2.6 × 1.1 m 区域的实际件数会变化。V1/V2 默认 L4 下限，V3 默认 L0 下限，连续两个至少 2,048 段窗口无碰通过率 ≥65% 晋级。连续两窗低于 20% 时允许退一级。

| 课程 | 折算玩具数 | 平移参考上限 m/s |
|---|---:|---:|
| L4 | 16 | 0.35 |
| L5 | 16 | 0.50 |
| L6 | 24 | 0.60 |
| L7 | 32 | 0.75 |
| L8 | 48 | 0.85 |
| L9 | 64 | 1.00 |

## Play 回放航点和 ToF

在仓库根目录运行。默认读取 `runs/t1_lab31_precision-walk-v2/latest.pt` 和存档的课程等级。也可把检查点路径放在 `play-precision` 后。使用原生 MuJoCo 与 Warp CPU，和 `eval-precision` 共用同一条推理与仿真路径，不连接机器人。

```bash
./t1.sh lab play-precision
./t1.sh lab play-precision --seed 42 --directions 0 90 180 -90 --distance 1.5 \
  --video play.mp4 --data play.npz
./t1.sh lab play-precision runs/t1_lab31_precision-walk-v2/latest.pt --data controls.npz
```

- 每个方向都从同一种子重置，单独测试一个航点，保持初始机头朝向。0° 向前，90° 向左，180° 向后。可用 `--distance` 指定 0.2–2.6 m，`--level` 指定 4–9。默认启用 deploy 扰动，`--dr-preset off` 关闭动力学与定位扰动，仍保留 V25 视觉扰动。
- 默认有桌面时用 ffplay 显示，无桌面时写入 `play.mp4`。指定输出后，加 `--live` 可同时打开窗口。图像叠加需要 Pillow，MP4 需要带 libx264 的 ffmpeg。无桌面默认使用 EGL，也可以指定已安装的 `MUJOCO_GL=osmesa`。只传 `--data` 无需创建图形上下文或安装视频工具。输出文件须为新文件。
- 左侧绿圈是 16 cm 到达区，虚线指向目标，黄箭头是目标朝向。标记只画在第三人称视图。左上角为机身视角的目标方位和标称水平视场，前方朝上、左侧为正。底部距离是仿真真值，方位和五维航点来自控制器收到的局部指令，可受定位误差影响。
- 右上为模拟 V25 的 288 × 190 光轴深度，右下为同一帧送入策略的 72 × 42 深度。暖色近，深蓝为 6 m 或无回波。`NEW` 为新帧，`HELD` 为两次采样间的沿用帧，`FROZEN` 为相机模拟冻结。Stamp 为送达帧的曝光时间戳，Age 按实际图像内容的来源时间计算。`--fps 10|25|50` 只改变视频帧率，控制与相机仍按 50 Hz 和 10 Hz 运行。

### 离线核对数据

NPZ 每个控制拍记录物理步进前的状态和发出的 12 维关节目标角。各方向的 `trial` 从 0 编号，`time_s` 每次重置从 0 开始，`frame_index` 在文件内连续编号。用相机索引读取深度，避免把两个频率直接按行对齐。

```python
import json
import numpy as np

with np.load("play.npz", allow_pickle=False) as data:
    i = 0
    j = int(data["frame_index"][i])
    print(json.loads(data["metadata"].item())["trials"])
    print(data["time_s"][i], data["waypoint"][i], data["target_rad"][i])
    print(data["raw_m"][j].shape, data["depth_m"][j].shape)
    print(data["depth_time_s"][j], data["source_time_s"][j], data["frozen"][j])
```

控制记录还包括世界系 `base_xy`、`base_yaw`、`goal_xy`、`goal_yaw`、累计碰撞事件 `toy_events` 和峰值力 `peak_n`。长度、角度和时间单位为米、弧度和秒。相机 `raw_m` 与 `depth_m` 分别为 [帧, 190, 288] 与 [帧, 42, 72]。启动时复制初始位姿模拟曝光延迟，首帧时间戳可为负数。冻结时两张图都保留上一帧内容，`source_time_s` 保留其原始时间。

## 真机迁移前检查

默认 deploy 动力学包括双侧接触摩擦、滚动摩擦、连杆质量和惯量、质心、载荷、关节增益与阻尼、执行器强度、位置偏差、8–20 ms 指令延迟、0/20 ms 本体反馈延迟、初态和外力。V1/V2 航点定位另加 XY 各 ±15 mm、偏航 ±0.015 rad 的回合偏置和 0/20/40 ms 延迟。这些范围是训练假设，需对照实机标定。

V25 固定 112° × 82°，10 Hz，288 × 190 光轴 Z 米制深度，0.25–6 m，下采样到 72 × 42。默认 enhanced 叠加延迟抖动、弱回波、边缘混合、角落偏差和冻结等压力测试。仅渲染地形，不含机身遮挡。没有后向相机，首次横移或后退到未观测区域仍可能撞到玩具。记忆只能利用已有观测。

```bash
./t1.sh lab preview-precision --level 4 --seed 42 --out precision.svg
./t1.sh lab eval-precision runs/t1_lab31_precision-walk-v2/latest.pt \
  --seeds 16 --directions 0 45 90 135 180 -135 -90 -45 --distance 1.5 --dr-preset deploy
T1_PYTHON="${T1_LAB31_VENV:-$PWD/.venv-t1-lab31}/bin/python" ./t1.sh monitor --logdir runs --port 16007
```

离线测试用原生 MuJoCo CPU 动力学、Warp CPU 光线和满强度 V25，相同种子配对各方向，固定初始机头朝向，单点冷启动，标称 0.20 m/s。可用 --dr-preset wbc 复测物理压力，off 关闭物理与定位扰动，视觉仍为满强度。报告各方位到达、零碰撞、出界、跌倒和超时。它不替代连续路线与真实传感器验证。

看板中 episodes 表示已结算航点段，walk_resets 是环境重置数。初始方位按机身水平 ±56° 划分，不能据此判断脚下是否已被观察。每 10 m 后轮碰撞的分母为有效推进距离。首次上机前核对关节顺序、增益、控制周期、相机安装、时间戳、定位质量及失联处理。先用记录数据回放，再用受保护的低速环境验证。控制器只输出目标角，未接入硬件通信或安全停机链路。
