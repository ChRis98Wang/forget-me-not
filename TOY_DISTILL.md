# T1 · Toy 关节角蒸馏

在 Forget-Me-Not 分支 `experiment/isaaclab-3.1-toy-distill` 使用 `./t1.sh lab toys-distill`。训练沿用 Toy 的单程扇形航点、地面、玩具碰撞和重置规则。与旧的 `lab toys` 五点往返独立，起点、终点和成功率不可混用。教师始终冻结。默认训练学生模仿教师，也可在蒸馏后单独启动带模仿约束的 PPO 微调。学生的输出是 12 个关节目标角，部署时只需学生权重和传感器输入。

## 安装与验收

在新目录检出以下两个仓库。已有 Toy Lab C 检出时可直接设置 `TOY_ROOT`。使用训练 C 时的 T1 模型和可信的已保存教师快照。不要在训练中的目录内切换分支。

```bash
git clone -b experiment/isaaclab-3.1-toy-distill https://github.com/ChRis98Wang/forget-me-not.git fmn-distill
git clone -b experiment/isaaclab-3.1-cat-c-dr https://github.com/ChRis98Wang/toy.git toy-cat-lab
export TOY_ROOT="$PWD/toy-cat-lab"
git -C "$TOY_ROOT" rev-parse HEAD
cd fmn-distill
# 新检出缺少 XML 时，放入教师使用的资产。现有文件保留。
cp -n /path/to/teacher/assets/t1.xml "$TOY_ROOT/assets/t1.xml"
export C_TEACHER=/path/to/frozen-C.pt
export CUDA_VISIBLE_DEVICES=GPU-REPLACE_WITH_ASSIGNED_UUID
./t1.sh lab doctor
./t1.sh lab install
./t1.sh lab smoke toys-distill --toy-root "$TOY_ROOT" --teacher "$C_TEACHER"
```

按 [Lab 环境说明](LAB31.md) 处理 580 驱动的实验安装。训练在 FMN 的独立环境中运行，Toy 提供源代码和资产。物理图默认开启，先核对 `PASS T1 Lab toys-distill`、`physics_replays_this_iter`、`valid_samples` 和 `numeric_reset`。短测为 4 个环境的两轮更新，包含换场、教师控制、学生控制、存档和加载，每轮 12 个控制步。不会覆盖正式训练目录。小规模短测不代表大批量显存验收。

若旧版在 `wp.capture_begin` 报 `Warp error: unknown stream`，更新本蒸馏分支并用新进程重跑上面的短测。相机构建 BVH 和渲染深度图都复用物理仿真已绑定的 Warp 流。默认 GPU 短测在两张地图上分别验证物理图，当前 Toy 版本每张地图执行 60 个物理步，其中 5 步预热，`physics_replays_this_iter` 应为 55。请保持 `--lab-graph` 开启。

## 回放学生并查看 ToF

在 FMN 根目录执行，使用与蒸馏时相同的 Toy C-DR 检出。只加载学生权重，控制器输入为 ToF、关节、IMU、期望航点和内部时序信息。无需教师权重或高程图。

```bash
export TOY_ROOT=/path/to/toy-cat-lab
STUDENT=/path/to/student.pt
./t1.sh lab toys-distill-play --toy-root "$TOY_ROOT" --checkpoint "$STUDENT" --toys 4
```

窗口默认停在首帧。按空格播放或暂停，右方向键推进一个 20 ms 控制步，T 切换深度面板，V 切换视角，R 重新开始。可用 `--no-paused` 自动播放，`--no-tof` 仅隐藏面板，深度仍送入策略。用 `--speed 0.5` 半速观看，不改变物理步长与动作频率。

左图是传感器实际交付的 288×190 光轴深度，保留当前视觉配置的噪声和丢点。右图是输入学生的 72×42 张量，按最近邻放大供查看。每格聚合 4 列和 4 或 5 行像素，在局部逆深度平面上校正斜率，保留有相邻支持的前景，再取均值。两图共用对数色标，暖黄表示近，蓝紫表示远，黑色表示无效读数。单位为米，6 m 是无效值。NEW 表示本步交付新图，HOLD 表示保持上一帧，Exposure age 表示从曝光到当前控制步的时间。相机标称 10 Hz，控制器 50 Hz，同一张图保持多个控制步是正常现象。

默认从 `latest.pt` 读取学生当前课程档。轻量 `student.pt` 未保存当前档时使用配置的起始档，可加 `--toys 64 --seed 990001` 明确指定场景。存档若使用了身体遮挡，需加训练时相同的 `--robot-mesh-dir`。默认沿用保存的相机配置。用 `--vision-dr off` 可检查无视觉扰动的采样，物理随机域仍生效。

```bash
./t1.sh lab toys-distill-play --toy-root "$TOY_ROOT" --checkpoint "$STUDENT" \
  --headless --steps 100 --dump-tof /tmp/student-tof.npz
```

导出只收集一回合，`--steps` 仅截短回放。文件每行对应执行动作前的一个控制步。含 `time_s`、`raw_m[N,190,288]`、`policy_m[N,42,72]`、曝光年龄 `age_s`、实际更新标记 `fresh` 和传入策略的标记 `policy_fresh`。旧版学生在相机冻结时可能仍收到计划采样标记，可用这两个字段核对。加 `--device cpu` 可在已装 Lab 的环境做无 CUDA 图短测。

## 24 GiB 卡上的 Trot 蒸馏扩容

在更新后的 FMN 蒸馏分支根目录运行。沿用原来的 `TOY_ROOT`，将 `CUDA_VISIBLE_DEVICES` 指向已分配的空闲卡。示例按原存档目录在 `runs/` 下编写。仅当原任务用过 `--robot-mesh-dir` 时，才需补上同一资产目录。

```bash
: "${TOY_ROOT:?请设置 Toy C-DR 目录}" "${CUDA_VISIBLE_DEVICES:?请指定一张空闲卡}"
RUN="$PWD/runs/fmn-trot-precision-gpu4-1798006129"
./t1.sh lab toys-distill-scale --toy-root "$TOY_ROOT" --from-run "$RUN" \
  --out "${RUN}-20g" --target-gib 20 --until 5000
```

脚本只读一次原目录的 `latest.pt`，校验 `frozen_teacher.pt` 的散列。它从 1024 个环境开始，按 128 个环境为单位搜索 256 至 4096 个环境。每档在单独进程内用相同起点试训 4 轮，包含物理仿真、相机、教师、学生采样、完整回放和反传。第一轮计入显存，速度取后 3 轮中位数。候选档若有数值故障、无效样本或缺少物理图回放，检查会报错。显存不足会缩小批次重新试跑。教师图捕获失败会打印错误并改用独立的新进程重测，保留物理图。

目标是训练时整张独占卡接近 20 GiB。每轮采样结束和更新结束各读取一次设备占用，覆盖 Torch、Warp、仿真及卡上其他进程。取各次读数最大值，优先在 19 至 20 GiB 内选环境步/秒最高的实测档，至少留 1.5 GiB。若没有命中就选预算内占用最接近目标的已测档。没有安全档会停止。未预占显存，测点之间的瞬时峰值和后续高难度场景仍可能超出测得范围。卡上若有其他大进程，请先换空卡。

选档后会从原始快照在新目录续训。可加 `--tune-only` 仅选档和准备目录。新目录的 `sizing.json` 含各档结果和后续恢复命令 `resume`。不会覆盖已存在的输出目录。续训保留网络、优化器、辅助头、冻结教师、课程窗口、随机域与接管日程。历史步数按原并行度累计。试跑产生的梯度与回合均丢弃。与正常恢复一样，重建仿真和记忆状态。增加环境后每次更新的样本变多，每张地图可能更快积累两个过关窗口，实际训练轨迹会变化。对比时看同档、同时间的纯学生出界率、轻碰达标率与有效步数。

原有 `toys-distill` 命令也可以只加 `--fast-distill --profile-every 25`，在原并行度做对照。快速路径的学生回放默认每块 64 个环境，支持 `--batch-envs 32` 等显式设置。采样只更新活跃记忆，回放只保存真实送达的深度帧。CUDA 下默认启用融合 V25 和教师规划、辅助监督两张确定性图，保留原物理图。可分别加 `--no-fused-tof` 或 `--no-teacher-graph` 排查。原始评估、上机输入、相机采样率和记忆容量保持不变。

在 `metrics.jsonl` 查看分段时间 `sample_camera_s`、`sample_student_s`、`sample_teacher_s`、`sample_env_s`、`sample_other_s` 和 `update_s`。采样分段含该时间段内的等待，环境段含物理仿真、重置和辅助监督。整卡用量见 `device_sample_used_mib` 和 `device_update_used_mib`，Torch 单轮分配与保留峰值见 `torch_peak_mib` 和 `torch_reserved_peak_mib`。教师与监督回放次数见 `teacher_graph_replays_this_iter` 和 `label_graph_replays_this_iter`。

## 轻碰达标率停滞时临时增加教师示范

默认关闭。在原来的 `./t1.sh lab toys-distill` 续训命令末尾加 `--plateau-assist`，保留 `--resume` 指向原目录的 `latest.pt` 和原训练参数。先确认原进程已保存并退出。使用扩容脚本生成的目录时，可用以下命令打印待执行的续训命令，把 `RUN` 指向扩容后的目录。确认 `--until` 高于最新保存轮次。

```bash
python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["resume"], "--plateau-assist")' "$RUN/sizing.json"
```

启用后会在 `latest.pt` 保留进度，后续续训自动沿用。加 `--no-plateau-assist` 关闭。旧存档未结算的半窗仍可正常升档，但不用于判断是否需要补示范。固定难度、评估和 PPO 不启用此选项。

判断依据是连续 3 个完整结算窗。每窗都要求学生到达达标、轻碰未达标，且同窗至少有 64 个教师回合。教师需同时通过两项门槛，轻碰达标率还须高出学生至少 10 个百分点。故障窗、原接管期和冷却期内的窗口均不累计。

触发后保留原固定示范环境。其余环境在新回合开始时以 25% 概率由教师执行整回合，前 800 个控制步保持，再用 800 步线性退回 0，之后冷却 3200 步。概率按每轮开始时的计数更新。学生通过一窗或出现数值故障时停止追加接管，已开始的回合不换控制器。只统计学生自主回合升档，随机域、学生输入和部署权重格式保持原样。

在 `metrics.jsonl` 查看 `plateau_misses`、`plateau_boost_started`、`plateau_probability` 和实控占比 `teacher_fraction`。在 `student_only` 和 `teacher_only` 中，`arrival_events_only`、`arrival_peak_only`、`arrival_both` 分别统计到达后仅次数超限、仅峰力超限、两者都超限的回合。三项与 `gentle_goals` 之和等于 `goals`。建议同一存档、同档位和同一批布局比较关闭和开启的结果，重点看额外接管退回 0 后的纯学生轻碰率、每回合事件数与平均峰力。

## 精准落足蒸馏

在原来的 `toys-distill` 续训命令后追加 `--precision-distill --plateau-assist`。两个选项独立，默认都关闭。`toys-distill-scale` 在试跑和正式训练中也会传递这两个开关。旧存档可以直接续训。新状态只在 `latest.pt` 中保存，后续恢复自动继承。可分别加 `--no-precision-distill` 或 `--no-plateau-assist` 关闭。重新加载前先让旧训练进程正常保存并退出。

从扩容目录打印带有两项改动的命令，在 FMN 根目录确认并执行打印结果。保留原来的 `--preset`、`--num-envs`、`--steps`、相机资产和冻结教师。若保存轮次已达到命令中的 `--until`，将它改为更大的累计轮次。

```bash
python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["resume"], "--precision-distill --plateau-assist")' "$RUN/sizing.json"
```

`--precision-distill` 对蒸馏的动作监督做两处调整。

1. 将学生限幅后与教师的 12 维关节目标分别通过 Toy 的正运动学，计算相同机身坐标系下四足的 XYZ 偏差。按米计算 Smooth L1，转折点为 1 cm。摆动足权重 2，支撑足权重 1，每步按足权重之和归一。将这一项以系数 1 加到原损失上，梯度直接传给学生动作头。保留原来的限幅前关节损失。FK 误差反映指令对应的足端几何差异，实测触地还受惯性、延迟和接触力影响。
2. 在已经采集的同一段轨迹上，对学生新增碰撞事件前最多 6 个尚未接触的控制步加权，50 Hz 下最多回看 120 ms。普通事件相对权重 2，回合峰力首次超过 60 N 前的权重 3，普通样本权重 1。重叠时取最大值，按整批有效样本归一后作用于关节与 FK 损失。触碰当步、持续接触、教师控制的动作没有额外加权。不会跨越重置、无效样本、控制权切换或采样段边界。相机、里程计、增量、落足计划和风险监督保持原有权重。

训练标签与加权掩码只进入损失计算。上机只运行独立学生，保留原有 ToF、本体、内部时钟、历史动作与航点输入。没有新增部署网络或高程图输入。PPO 和独立评估均不启用该开关。

日志中的 `fk_xy_error_cm`、`fk_z_error_cm`、`fk_swing_xy_error_cm` 汇总所有有效样本。`precontact_steps`、`prehard_steps` 只计学生加权步，后者是前者的子集。无碰撞前样本时不填 `fk_pre_xy_error_cm` 和 `precontact_joint_mae_rad`。在相同布局、速度和随机域下，先比较停止追加接管后的纯学生轻碰达标率，再看峰力、碰撞次数和到达率。加权后不宜直接跨版本比较总损失。

## 并行实验 B · 由学生预测的落足计划修正动作

A 和 B 都训练四足落点预测。A 把这项任务用于监督视觉记忆。B 还让动作头在每个 50 Hz 控制步直接使用学生预测的四足水平位移。实验要回答的问题是，在相同到达率下，学生能否减少踩碰次数和冲击峰值。

**已有 A 在跑时**，在更新过的 FMN 目录下，设置 `RUN` 指向原 Trot 学生训练目录，`TOY_ROOT` 指向配套 Toy C-DR，`GPU_B` 为另一张已分配的空卡。源目录必须有 `latest.pt`、`frozen_teacher.pt`，并且原来已有落足计划监督。支持 `trot-precision` 和 `trot-precision-sync`。若原训练用了机器人网格，命令会尝试从 `sizing.json` 找回路径，路径已变时传入 `--robot-mesh-dir` 指向相同资产。

```bash
: "${RUN:?原学生训练目录}" "${TOY_ROOT:?Toy 代码目录}" "${GPU_B:?另一张空卡}"
B="${RUN%/}-plan"
CUDA_VISIBLE_DEVICES="$GPU_B" ./t1.sh lab toys-distill-plan \
  --toy-root "$TOY_ROOT" --from-run "$RUN" --out "$B" --until 10000
```

该入口只启动 B，要求新目录。`--until` 为累计轮数，须高于源存档轮数。原任务可以继续写入，B 固定读取一次完整存档，继承冻结教师、学生参数、Adam 动量、课程窗口和随机域设置。仿真环境及记忆按常规续训重新初始化。默认同时开 `--precision-distill` 和 `--plateau-assist`，若 A 未开对应选项，分别用 `--no-precision-distill`、`--no-plateau-assist` 对齐。两种模式均只用纯学生回合判定升档。

**需要严格的同起点对照时**，改用下面的命令。两个输出目录都要是新目录。它只准备文件并打印两条命令，在两个终端分别设置 `CUDA_VISIBLE_DEVICES` 后执行对应命令。每组的 `plan_fork.json` 记录源存档 SHA256、起始轮次和续训命令。中断后使用其中的 `resume`，无需再次派生。

```bash
./t1.sh lab toys-distill-plan --toy-root "$TOY_ROOT" --from-run "$RUN" \
  --control-out "${RUN%/}-control" --out "${RUN%/}-plan" --until 10000 --prepare-only
```

**动作和梯度**。B 共享原落足预测头，从 FMN 记忆和本体预测每条腿从离地到落地的 XY 位移。映射网络由本体、时钟和航点生成每条腿的 3×2 矩阵，将该腿的预测位移转为 3 个关节修正量。矩阵输出层从零开始，初始动作和 A 一致。修正按下一控制步的 Trot 摆动相位平滑开关，支撑相为零，每关节修正上限 0.08 rad，合成后仍执行原关节限幅。动作损失训练修正映射和原动作路径，经过预测 XY 的那条梯度停止，落足标签继续直接训练预测头和记忆。学生输入保持 ToF、关节反馈、IMU、历史指令、内部时钟和航点。教师计划、真实接触、真实地形都不作为学生输入。B 的 `student.pt` 需使用本次更新后的 `JointController`。

**验收**。训练日志的 `plan_residual_abs_rad` 是有效样本所有关节的平均绝对修正量，`plan_joint_mae_gain_rad` 是同一状态下关掉修正后的关节 MAE 减去启用时的 MAE，正值代表当步模仿误差下降。两者均含示范，不能替代闭环验收。用相同教师、固定留出地图、相同速度和随机域，比较 A、B、B 关闭修正三组的纯学生轻碰率、到达率、每回合事件和峰力。下面给出 B 的两次独立评估。在同一轮数下把 `$B` 换成 A 目录，仅执行启用行所用的常规评估，即可得到 A 对照。若使用网格，在两条命令中都传入原 `--robot-mesh-dir`。

```bash
EVAL=(--toy-root "$TOY_ROOT" --toys 12 --seed 990001 --layouts 5 --num-envs 256
      --progressive-timeout --eval-full-dr --eval-student "$B/student.pt")
./t1.sh lab toys-distill "${EVAL[@]}" --out "$B/eval-12"
./t1.sh lab toys-distill "${EVAL[@]}" --ablate-plan --out "$B/eval-12-off"
```

评估时使用固定的 `student.pt` 快照，核对两份 `evaluation.json` 内权重 SHA256 一致。`--ablate-plan` 只允许对 B 做独立评估，临时移除摆动修正，保留共同训练后的主网络，不修改权重。

## 高速 Trot 学生，网格深度与时间同步

新实验 `trot-precision-sync` 和原 `trot-precision` 共用冻结教师、升档规则和采样预算。同步版还改变了相机、记忆读取、航点误差和摩擦锥。两组比较只能判断组合效果。要单独测自身遮挡，可在两个新目录分别带和不带 `--robot-mesh-dir`，固定其余参数。

更新两个原实验分支后，在 FMN 目录运行。先把 `TROT_PT` 设置为 20 号教师已保存的 .pt 文件绝对路径（GPU 7，Trot Precision，第 13998 轮，64 玩具），设置 `TOY_ROOT` 指向更新后的 Toy C-DR，并用 `CUDA_VISIBLE_DEVICES` 指定一张已分配的空卡。以下命令使用真正的 T1-V2 肢体网格。

```bash
: "${TOY_ROOT:?请设置 Toy C-DR 目录}" "${TROT_PT:?请设置教师文件}" "${CUDA_VISIBLE_DEVICES:?请指定空闲卡}"
MESH="${T1_MESHDIR:-$TOY_ROOT/robot_source/meshes}"
OUT="runs/fmn-trot-mesh-$(date +%Y%m%d-%H%M%S)"
ARGS=(--toy-root "$TOY_ROOT" --teacher "$TROT_PT" --teacher-toys 64 --preset trot-precision-sync --robot-mesh-dir "$MESH")
./t1.sh lab smoke toys-distill "${ARGS[@]}" &&
./t1.sh lab toys-distill "${ARGS[@]}" --num-envs 256 --out "$OUT"
```

- **场景成像**。每张地图根据实物碰撞尺寸生成地面、盒、球、圆柱以及三种朝向的胶囊三角面，整批环境共享 Warp 网格。沿 V25 的 288×190 像素射线取最近面，使用光轴深度。省略 `--robot-mesh-dir` 时仍为场景三角网格，仅关闭机器人自身遮挡。
- **自身遮挡**。从指定目录加载四条腿各 4 个二进制 STL（米制，分别是 HIP_ROLL、HIP_PITCH、KNEE、FOOT）。按曝光时刻的 14 个关节角更新各连杆与相机的相对位姿，与场景取最近交点。机身固定壳包含光学窗口，排除在渲染之外。25 cm 内的遮挡返回无效深度，不能看穿近物。指定目录后缺件立即报错。续训、PPO 和评估沿用原目录参数并校验资产内容，允许目录搬迁。STL 和教师快照由本地提供，不上传。
- **实机接口**。原始光轴深度经过 V25 随机化和 72×42 降采样后进入视觉网络。学生只接收单目深度和时间戳、44 维本体与时钟、5 维航点，输出 12 个目标关节角。仿真用的真实关节、法向、反射率、网格标识、地形高程和教师落点都不作为额外网络输入。部署加载 `student.pt` 无需网格或教师。深度和控制采样需使用同一个单调时钟。
- **时间对齐**。10 Hz 新曝光才写记忆，冻结、重复帧不重复写入。用本体里程计把记忆位置对齐到曝光时间。默认 paper 配置保留 6 层、8 头、40 个近期槽和 160 个长期槽，50 Hz 动作更新时额外查询最近 8 个槽。控制器默认拒收超过 150 ms 的新曝光，断流超过 500 ms 报错。上层控制程序需处理故障并切入已验证的安全控制。
- **物理和视觉随机域**。保留 deploy 电机、摩擦、延迟和 V25 噪声，另加每回合固定航点坐标误差（每轴最大 ±2 cm）和朝向误差（最大 ±2°），按物理强度缩放。4–8、12–20、24–48、64 及以上各档，全物理概率依次为 20%、40%、60%、75%，强视觉概率为 30%、50%、70%、70%。强视觉扰动随训练升高。学生及同场校准使用椭圆摩擦锥，后轮物理仍为有限宽度圆柱，前足仍为球。训练的接触模型可能和原教师不同，先检查新校准结果。
- **检查运行记录**。在 `dr_resolved.json` 中检查 `vision.renderer=warp_toy_mesh`、`vision.robot_mesh_sha256` 和 `contact_cone=elliptic`。在逐轮记录看 `robot_occlusion`、`dr_tof_fresh_hz`、`dr_tof_age_ms_mean`、`dr_tof_timeout_share`、学生实控的到达、轻碰、超时和数值故障。课程从 4 个玩具起步，最高 80，纯学生连续两窗达标才晋级。

### 纯学生压力测试

训练存档后独立评估。下面每档使用 5 张留出地图，所有环境同时启用全强度物理和重度 V25。常规混合随机域测试可去掉 `--eval-full-dr` 并改用新的输出目录。启动评估前分配空卡。

```bash
for LEVEL in 4 16 64 80; do
  ./t1.sh lab toys-distill --toy-root "$TOY_ROOT" --robot-mesh-dir "$MESH" \
    --eval-student "$OUT/student.pt" --eval-full-dr --toys "$LEVEL" \
    --seed 990001 --layouts 5 --num-envs 256 --out "$OUT/holdout-full-$LEVEL" || break
done
```

网格和随机域是仿真假设。真实相机的内外参、深度单位、曝光与反馈延迟分布、关节顺序和方向、命令限幅、PD 响应与保护停机都需在本机独立核对。先做实录回放与受保护低速测试，通过仿真不等于允许直接高速上机。

## Precision Trot 单程蒸馏

用 GPU 7 上保存的 `trot-precision` 教师快照新建学生。教师文件可来自仍在训练的机器，蒸馏会复制并冻结启动时读到的版本。下列命令在已分配的空闲卡上运行，保留正在训练的教师进程。设置上文的 `TOY_ROOT` 和 `CUDA_VISIBLE_DEVICES` 后执行。

```bash
export TROT_PT=/path/to/trot-precision/latest.pt
OUT="runs/fmn-trot-$(date +%Y%m%d-%H%M%S)"
./t1.sh lab smoke toys-distill --toy-root "$TOY_ROOT" --teacher "$TROT_PT" --preset trot-precision &&
./t1.sh lab toys-distill --toy-root "$TOY_ROOT" --teacher "$TROT_PT" --preset trot-precision --out "$OUT"
```

- 预设检查教师的步态、当前档位、步频与支撑占比。沿用存档的自适应开关、形状、扇形角与末航点偏移。换档边界使用本轮时钟，忽略 `next_teacher_speed` 和 `teacher_speed_cap`。高速 Cat 与 Trot 可同速，按存档的 `gait` 区分。教师用 Toy 的步态与落点规划生成标签，学生只读取 ToF 深度、本体与航点。
- 课程从 4 个玩具开始，最高 80 个，教师存档来自 64 个玩具也适用。使用渐进物理与视觉随机域、各档同协议教师校准、动作变化量权重 0.3。保留每窗至少 2048 个纯学生回合、连续两窗达标的晋级规则。短测仅查连通性，跳过长校准。
- 新预设以 0.01 权重监督摆动脚的计划位移。用 Toy 在真实仿真状态中锁定的目标减去离地点，转到当前水平航向坐标系，剔除无效目标、非摆腿和隔离样本。这个计划与带延迟观测下的瞬时教师动作可能有差异。只在训练中从记忆与本体特征预测 XY，不作为网络输入。地形辅助损失对同帧背景和凸起分别求均值后等权合并。用 `--foothold-weight 0` 关闭计划头并恢复旧版地形权重。独立部署的 `student.pt` 不含辅助头、IK 或高程图。
- `foothold_plan_error_cm` 是有效摆腿标签上的二维预测距离均值，不代表实测落地误差。`student_forward_mps` 与 `teacher_forward_mps` 只计各自实控的有效步，按重置前世界 X 位移和控制时长计算。没有实控步的一侧不报数。与自主到达率、轻碰达标率、凸起误差和超时率一起观察。
- 默认 256 个环境，展开 128 步（2.56 秒），每次分 8 条环境轨迹计算梯度。前 63 轮教师示范，随后 312 轮退火，每 25 轮换图，晋级时提前换图。5000 轮的总样本数等于同规模 32 步的 20000 轮，参数更新次数少四分之三。用 `--steps 32` 或 `--steps 64` 做对照时，默认交接、换图、存档及总样本预算按控制步折算。固定示范环境和晋级后短期接管均保留。
- 续训用 `./t1.sh lab toys-distill --toy-root "$TOY_ROOT" --preset trot-precision --resume "$OUT/latest.pt" --until 6000`，保留首次自定义的环境数、展开步数及其他训练参数。目录中的 `frozen_teacher.pt` 会自动加载。不要指定旧 Cat 学生或替换冻结快照。独立验收使用下文的 `--eval-student`，不带预设。

## 单程终点与训练时限

更新 FMN 和 Toy C-DR 两个原分支后再运行。新实验的最后一个航点放在世界坐标 x = 3.27 m，机身基座严格越过 x = 3.12 m 即到达。中途换航点不重新计时。末步越线且没有出界或摔倒仍算到达。扇形采样的水平全角默认 112°，与 V25 水平视场一致，实际采样受场地边界和前进方向限制。深度相机和学生输入维度不变。

蒸馏和 PPO 的新课程默认启用 `--progressive-timeout`。每档建场时设置时限，教师和学生读取相同的剩余秒数。晋级重建地图后再切换时限。固定玩具数训练、教师与学生独立评估均默认 18 秒。

| 课程玩具数 | 单回合仿真时间 | 50 Hz 控制步数 |
| --- | ---: | ---: |
| 4、6、8、12 | 22 秒 | 1100 |
| 16、20、24、32 | 20 秒 | 1000 |
| 48、64、80、96 | 18 秒 | 900 |

* `--no-progressive-timeout` 固定 18 秒。对照旧路线加 `--finish-lead-m 0 --fan-fov-deg 60`。单独测试末航点改动时仅换成 `--finish-lead-m 0.15`。独立评估可显式加 `--progressive-timeout` 复测当前档位的训练预算，选师和最终验收统一用 18 秒。
* 教师校准沿用当前档位的时限、末航点、扇形角和物理分布。手动引用的 `evaluation.json` 也须匹配。旧报告缺少这些字段时按 18 秒、0 m 引导偏移和 60° 处理。日志记录 `episode_seconds`、`max_episode_length`、`next_episode_seconds`、`finish_lead_m`、`fan_fov_deg`。用 `--resume` 保持原窗口的协议，旧学生切换新协议时用下文的 `--init-student`。
* 教师和学生按存档匹配步态和步频。Cat 的 0.20、0.30、0.40、0.50 m/s 分别对应 0.86、1.20、1.60、2.00 Hz。高速 `trot-precision` 的 0.60、0.80、1.00 m/s 分别对应 1.92、2.56、3.20 Hz。新版高速 Cat 从 0.60 到 1.00 m/s 每档 0.10，按存档时钟加载，默认重置相位为 0.25。未提速的旧 Cat 权重继续使用 0.86 Hz。要蒸馏高速教师，先单独验证对应快照，然后通过 `--teacher` 在新目录启动。部署端从 `student.pt` 加载步频，控制频率仍为 50 Hz。标称速度不代表实测速度。

* 教师启用 `adaptive_speed` 时，训练端把当前航点传给同一套落脚规划，随转角和净空调整前瞻，步频保持固定。学生模仿最终关节目标，不接收教师速度调整值或额外地形观测。

## 玩具形状与深度相机

新蒸馏任务和独立教师评估默认读取教师存档中的 `record.toy_shapes`。独立学生评估沿用学生存档，旧存档按 `classic` 处理。用 `--toy-shapes rich` 可显式测试更丰富的布局。多教师对比时如果训练形状不同，请为本次评估指定同一个形状集合。教师校准和续训核对形状集合，切换集合请用新目录和 `--init-student`。

* `classic` 用方块、圆柱和球。`rich` 还包含长条、扁圆盘和沿 X、Y、Z 轴放置的胶囊。两种布局在相同地图种子下共用玩具的平面中心。
* 旧版相机先用包围盒筛选候选，再求射线与有限圆柱侧壁和两端半球的最近交点及法向。学生依旧只收到深度帧、本体信息和航点指令。玩具形状、精确高程和碰撞标签不进入推理观测。
* `metrics.jsonl`、`dr_resolved.json` 和 `evaluation.json` 的 `toy_shapes` 表示实际场景。后者还在每个结果的 `trained_toy_shapes` 记录该策略训练时的设置。

## 从停在 4 玩具的学生继续改进

保留原任务目录。新命令从旧 `latest.pt` 加载学生和可匹配的辅助头，在新目录重建优化器、课程窗口和场景，自动找同目录的 `frozen_teacher.pt` 并核对教师和机器人的 SHA-256。适合已经完成教师交接的学生。尽量先用 [Toy 分档评估](https://github.com/ChRis98Wang/toy/blob/experiment/isaaclab-3.1-cat-c-dr/EVAL_TEACHER.md) 对照原生、FMN、弱扰动与全强度的表现。

```bash
export OLD=/path/to/fmn-cdr80-gpu7-20261222-150324
out="runs/fmn-cdr80-adaptive-$(date +%s)"
./t1.sh lab toys-distill --toy-root "$TOY_ROOT" --init-student "$OLD/latest.pt" \
  --teacher-toys 80 --course-max-toys 80 --progressive-dr --adaptive-course --progressive-timeout \
  --layouts 5 --delta-weight 0.3 --teacher-only-iters 0 --anneal-iters 1 \
  --demo-fraction 0.125 --num-envs 256 --steps 32 --batch-envs 32 \
  --lr 0.00005 --until 20000 --out "$out"
```

新实验从 4 个玩具开始。上例仅保留 32 条固定示范环境和晋级后短时间的教师接管。课程只统计学生独立完成的回合。要从随机初始化开始，用 `--teacher "$TEACHER80"` 替换 `--init-student "$OLD/latest.pt"`，去掉 `--teacher-only-iters 0 --anneal-iters 1` 恢复默认示范和交接。原样续训用 `--resume` 且保持训练参数一致，不能中途切换新目标或替换当前窗口门槛。

### 随机域与升档

以下均为可选实验参数，未在真实 80 玩具教师上调优。两个选项可单独启用。

| 玩具数 | 物理全强度概率 | V25 重档概率 | 到达 / 轻碰目标 | 到达 / 轻碰下限 |
| --- | ---: | ---: | ---: | ---: |
| 4、6、8 | 20% | 30% | 75% / 50% | 65% / 40% |
| 12、16、20 | 40% | 50% | 75% / 45% | 65% / 35% |
| 24、32 | 60% | 70% | 70% / 40% | 60% / 30% |
| 48 | 60% | 70% | 65% / 35% | 55% / 25% |
| 64、80、96 | 75% | 70% | 65% / 35% | 55% / 25% |

- `--progressive-dr` 按表改变新回合的抽样比例。物理弱档保留原来的 0.2 扰动幅度，V25 保留 30,000 控制步的重档强度渐变。评估学生仍用完整 deploy 分布。日志同时给出目标概率、观测到的活跃环境比例，以及全强度和弱档的回合、到达、轻碰和超时计数。不同分组的回合数受回合长度影响。
- `--adaptive-course` 包含逐档教师校准，从 4 玩具开始。用独立布局和同档物理分布评估本次冻结教师。到达、轻碰两项分别取教师实测的 90%，再限制到表格中相应的下限和目标之间。缺失有效参考、有故障或无轻碰达标回合时保持表中目标。每窗至少 2048 个学生回合，零数值故障，连续过两窗才升级。报告写入 `calibration/toys-N/evaluation.json`。手动提供 `--teacher-reference` 时必须匹配快照和物理分布，同档至少两个不同布局且预算完整。外部验收另用新种子。
- `--delta-weight 0.3` 在绝对关节角回归旁增加连续两帧 12 维目标角变化量的 Smooth L1。排除重置、控制权切换和无效样本。记录 `delta_pairs`、`delta_mae_rad`、`delta_loss`。输入和部署网络均保持不变。

### 独立 PPO 微调

用已蒸馏的学生在当前瓶颈档做短程微调。例子固定在 4 个玩具，保留完整 deploy 和 V25 扰动。也可以换为已经学到的其他难度。不要同时传入 `--resume` 或保留教师示范环境。若希望从首档重新走课程，去掉 `--toys 4` 并加 `--adaptive-course --progressive-dr --course-max-toys 80`。

```bash
tuned="runs/fmn-cdr80-ppo-$(date +%s)"
./t1.sh lab toys-distill --toy-root "$TOY_ROOT" --ppo-from "$out/latest.pt" \
  --toys 4 --teacher-toys 80 --delta-weight 0.3 --ppo-weight 0.01 --ppo-std 0.03 \
  --ppo-epochs 3 --lr 0.00001 --num-envs 256 --steps 32 --batch-envs 32 \
  --until 1000 --out "$tuned"
for run in "$out" "$tuned"; do
  ./t1.sh lab toys-distill --toy-root "$TOY_ROOT" --eval-student "$run/student.pt" \
    --toys 4 --seed 990001 --layouts 5 --num-envs 256 --out "$run/holdout-4"
done
```

学生自主采样，教师只在学生访问的状态上提供监督。保留关节、里程计和已开启的辅助损失。PPO 对归一化空间的高斯动作保存裁剪前的样本及联合对数概率，实际关节目标仍按限位执行。按完整环境序列重放记忆。GAE 使用 γ=0.99、λ=0.95，遇到终止或无效段停止，仅采样段的非终止末端使用下一状态价值。裁剪范围 0.2，估计 KL 超过 0.02 时提前结束该轮更新。Critic 使用本体和航点，其余特权通道填零。教师扫描、地形标签和风险标签均不进入学生推理。

每步奖励为 5 × 世界 x 净位移（米）减 0.005。到达加 4，轻碰达标再加 2，摔倒扣 4，出界扣 3，超时扣 2。每个新碰撞事件扣 0.25，按每个事件的对数峰力增量再扣 0.20 倍，接触时长按秒扣 0.5 倍。超时是任务失败。比较同一组留出地图上确定性学生的到达、无碰撞、轻碰和超时，同时检查 `ppo_samples`、`ppo_approx_kl`、`ppo_clip_fraction`、`ppo_epochs` 和关节误差。不要用探索采样时的分数直接替换部署权重。

## 对照组沿用原有 80 玩具教师蒸馏配置

在本分支的已安装目录内运行。先设置 `TOY_ROOT`、`TEACHER80` 和已分配空闲卡的 `CUDA_VISIBLE_DEVICES`。教师使用 80 玩具档实际保存的权重。若教师还在更新，请先复制并固定一份，再用于短测和正式训练。

```bash
git pull --ff-only origin experiment/isaaclab-3.1-toy-distill
: "${TOY_ROOT:?请设置 Toy C-DR 仓库路径}" "${TEACHER80:?请指定 80 玩具教师文件}"
opts=(--toy-root "$TOY_ROOT" --teacher "$TEACHER80" --teacher-toys 80 --vision-dr v25 --lab-graph
      --no-progressive-timeout --fan-fov-deg 60 --finish-lead-m 0)
out="runs/fmn-cdr80-$(date +%s)"
./t1.sh lab smoke toys-distill "${opts[@]}" --toys 80 &&
./t1.sh lab toys-distill "${opts[@]}" --course-max-toys 80 --calibrate-course \
  --num-envs 256 --steps 32 --batch-envs 32 --until 50000 --out "$out"
```

- `--teacher-toys 80` 读取教师存档的 `task.toys` 或 `record.toys`，二者同时存在时必须相同。忽略下一档计划，缺失或不匹配时在建场前报错。正式训练冻结到 `frozen_teacher.pt`，验证 SHA-256，续训时可省略教师路径。
- `--toys 80` 仅用于上述短测，验证密集地图下的相机、动作标签、物理图和学生更新。正式训练省略它，从 4 玩具开始。按上面的参数，监控第一轮应看到 `teacher_toys=80`、`toys=4`、`course_max_toys=80`。如需固定难度对照才在正式训练使用 `--toys 80`，同时去掉课程选项。
- `--calibrate-course` 为可选实验。首次进入 24、32、48、64、80 等档时单独评测冻结教师。每档默认 3 个布局，从训练种子加 1,000,000 起，每布局最多 256 个首次结束的回合。物理使用 deploy，教师使用自己的扫描。每项升档门槛分别取默认值和该档教师实测值的较小值。只看同档结果，保留学生独立回合数、两窗连过、无数值故障要求。无轻碰达标或有数值故障时保留原门槛。评估报告在 `calibration/toys-N/evaluation.json`。评估期间会暂停学生更新，报告不计入学生表现。对照实验省略该开关，独立验收另用新种子。
- 续训保留课程、教师、视觉扰动进度与门槛，重建当前场景及记忆。继续使用相同的环境数和采样参数。旧版固定档或跳过 80 的存档保留原设定。要采用新课程请使用新目录。

```bash
./t1.sh lab toys-distill --toy-root "$TOY_ROOT" --resume "$out/latest.pt" \
  --num-envs 256 --steps 32 --batch-envs 32 --until 50000
```

### 随机域怎么验收

未开启 `--progressive-dr` 时，物理端每个回合重采样 Toy 的 deploy 参数，含质量、质心、惯量、PD、延迟和推扰。全强度抽样概率 75%，弱档 25%，弱档围绕标称值按 0.2 缩放。相机独立使用 V25，轻档概率 30%，重档概率 70%。重档上限在每个环境累计 30,000 个控制步后升满，只在回合重置时重新采样。相机与物理的强弱分组不能混用。

新训练默认使用 `--vision-seed-mode layout`。V25 按 `(地图种子 << 32) + 环境编号` 分配随机流，避免相邻地图错位复用相机参数。地图、物理、教师接管的随机流和扰动范围保持原样。续训和学生评估默认沿用存档里的 `vision_seed_mode`，缺少该字段的旧存档沿用 `legacy`。同一目录续训不能切换。对比新旧学生时，两边评估都加 `--vision-seed-mode layout`，并固定 `--seed`、`--layouts`、`--num-envs` 和 `--toys`。学生评估的 `evaluation.json` 记录实际使用的模式。

`metrics.jsonl` 和 TensorBoard 每轮记录采样开始时全强度占比、求解器地面摩擦范围、指令与反馈平均延迟、视觉重档占比、实际平均扰动强度、基础延迟以及新回合的强度上限。按旧回合重置前的物理档位分别累加 `dr_full_*` 和 `dr_weak_*` 的学生自主回合、到达与轻碰达标数。先按同档求和，再算百分比。首图读回保留在 `dr_resolved.json`。随机域参数不输入学生。只给教师训练用的 WM 也不参与学生推理。

## 先比较两份 C-DR，再用胜出的教师蒸馏

在本分支已可运行的 Lab 环境执行。设置 `TOY_ROOT` 为含 `assets/t1.xml` 的 Toy C-DR 检出，`FRESH_PT` 和 `TRANSFER_PT` 指向两份真实的教师权重，按分配只暴露一张空闲卡。训练日志的末轮可能晚于最近权重，候选的轮次和 SHA-256 以实际读到的文件为准。选择前会在新目录中复制每份权重一次，后续同一路径的原子换档不会改变对比。

```bash
run="runs/cat-compare-$(date +%s)"
./t1.sh lab toys-distill --toy-root "$TOY_ROOT" --select-teacher \
  --teacher "$FRESH_PT" --teacher "$TRANSFER_PT" \
  --seed 890001 --layouts 3 --num-envs 256 --out "$run" &&
./t1.sh lab smoke toys-distill --toy-root "$TOY_ROOT" --teacher-selection "$run/selection.json" &&
./t1.sh lab toys-distill --toy-root "$TOY_ROOT" --teacher-selection "$run/selection.json" \
  --num-envs 256 --steps 32 --batch-envs 32 --until 50000 --out "${run}-student"
```

每份教师在 4、16、64、80 玩具各测 3 个相同布局，每个布局 256 个首回合。先排除数值故障及未达到学生首档门槛的教师，再按四档轻碰达标率等权平均排序，同分比较无碰到达和到达。选师的四个难度不限制学生从首档开始。分档结果在 `toys-*/evaluation.json`。若均未达标，保留 `selection.json` 诊断结果，停止自动串联。也可直接用下文的 `--teacher` 指定一份已验证权重。选师目录要保留在原位置，正式训练或续训前会校验所选快照的 SHA-256。

### 观察学生是否学到了摆腿和前进

- 新训练每张地图随机保留约 12.5% 的环境做整回合教师示范，始终至少留一个非固定环境。其余环境按原来的接管概率退火。每回合只由一方控制，双方经历的状态都有教师动作标签。短测第二张图专测学生接管，关闭保留示范。
- 新训练按教师目标时刻的四足时钟给摆动腿 2 倍、支撑腿 1 倍的关节模仿权重。每个控制步除以四腿权重之和。对照用 `--demo-fraction 0 --swing-weight 1`。两项均为待验证的训练参数，旧存档续训沿用旧值。与权重不同的教师比较时从新目录开始。
- 学生实际接管状态的误差看 `student_mae_rad`，教师示范状态看 `teacher_mae_rad`。摆动和支撑看 `swing_mae_rad`、`stance_mae_rad`。将总体 `joint_mae_rad` 和照抄上次关节指令的 `copy_mae_rad` 在同一批有效样本上比较。只有误差下降且纯学生到达、轻碰改善，才支持替换基线。
- `teacher_only` 与 `student_only` 分开记录。示范环境与学生环境不同，在线统计用来诊断，正式比较仍需同种子的独立评估。首档先用下方的独立验证命令并将两侧都设为 `--toys 4`。新目录训练时切勿传 `--toys 4`。
- 监控器读取 `metrics.jsonl` 或 TensorBoard。仅当两份权重都写完时更新 `progress.json` 的 `through`。若接管退火后反复超时，先核对复制上帧基线、摆腿误差与学生落地表现。高程和风险仅作训练监督，不会增加学生输入。

## 单档评估教师

支持完成 WM/FPM 预热且 FPM 已工作的 Waypoint Cat 和高速 Waypoint Trot 快照。要求步态为 `cat-smooth` 或 `trot-precision`，使用 `world_ik_v1`、9×9、扇形航点、deploy、0.5 N 触碰后继续。教师评估只加载并冻结 Policy 和 FPM，保留原始教师的选点、IK 和动作修正。蒸馏开启风险监督时还会尝试加载冻结的 ContactRisk。A、B、C 或同接口的高速教师可在匹配的场景和时限下比较。严格首碰终止的 Trot、直接关节动作分支和预热权重会被拒绝。

```bash
./t1.sh lab toys-distill --toy-root "$TOY_ROOT" --eval-teacher \
  --teacher "$C_TEACHER" --teacher /path/to/frozen-A.pt \
  --seed 890001 --layouts 3 --num-envs 256 --toys 64 --out runs/teacher_selection
```

只有一份权重时删去第二个 `--teacher`。每个种子、每个环境只记第一条完整轨迹，默认最长 900 步，超时算失败。默认三个布局共 768 个回合。教师和学生使用相同的初始相位采样和静态站姿延迟队列。与原 TGI 训练的相位参考初始化略有差别。多份存档在相同场景种子和随机域设置下评测，轨迹分叉后噪声序列不保证逐点相同。

`evaluation.json` 记录各场景及总计。排序优先减少首回合数值故障，然后依次比较无碰到达、轻碰达标、到达、平均事件次数、平均峰值力。轻碰达标要求到达、事件 ≤ 2 次、峰力 ≤ 60 N，包含零碰到达。故障和样本量需要单独检查。保留所选快照及 SHA-256，别把训练器持续改写的 latest.pt 当作固定教师。

## 学生从 L0 开始

**正式蒸馏请省略 `--toys`。** 即便冻结教师来自 64 或 80 玩具，学生也从 4 玩具开始。保留 `--toys N` 可做固定难度实验，旧固定难度存档恢复时维持原设置。教师和学生的独立评估仍默认固定为 64 个玩具。

* 新版 L0 到 L10 依次为 4、6、8、12、16、20、24、32、48、64、80 个玩具。80 玩具教师默认止于 L10。其他教师默认再加 L11 的 96 玩具。可用 `--course-max-toys 80` 或 `--course-max-toys 96` 指定。
* 未开启 `--adaptive-course` 时，每个窗口至少 2048 个完整的学生独立回合，同级跨图累计。教师控制的回合用于训练，不计入升档。到达率 ≥80%、轻碰达标率 ≥65% 且学生回合没有数值故障时通过一窗。两项都以全部学生独立回合为分母。未通过时保留难度，清空连续达标数。连续通过两窗后升一级并重建场景与视觉记忆。满级通过记为 `complete`，继续训练至指定轮次。
* 升级后下一轮新回合的教师接管概率下限为 25%，在 50 轮内线性回落到 0，与原全局退火概率取较大值。每回合保持同一控制方。教师始终为学生实际经历的状态提供角度标签。
* 24 玩具以上（含 24）的难度可以选用 `--teacher-reference runs/teacher_selection/evaluation.json`，多个难度分别传入。只使用同一教师文件在对应玩具数、deploy、无数值故障评估中的到达率和轻碰率，分别与默认门槛取较小值。优先用多个留出布局和充分的样本。没有报告就保持默认值。报告随课程状态保存，恢复时可以为尚未开始的难度补充。不要用不同难度的训练窗口代替评估。
* 日志中 `level`、`toys` 是采样时的难度，`next_level`、`next_toys` 是下一轮难度。`course_decision` 显示窗口决策。用 `window_episodes`、`window_goal_rate`、`window_gentle_rate`、`window_faults`、`course_goal_min`、`course_gentle_min` 和 `course_streak` 看样本量、表现、门槛和连续达标数。窗口结算时会另存一次最新进度。

## 训练专用的地形与接触监督

**学生唯一的环境感知输入是前向 ToF 深度图。** 另有 44 维本体与时钟、5 维航点。采样和回放均遵守这个限制。回放还需要帧到达标志、重置标志和采样时的槽位选择记录。高程、碰撞、教师风险分数和仿真位姿只参与生成标签或计算误差，均不进入学生的视觉编码器、记忆库或动作头。两个训练头的输出也不会反馈给策略。

保留原有 Transformer-XL 的 40 个近期槽位、160 个长期槽位和位姿对齐。训练器从记忆读出另接两项监督，更新共享的 CNN 与 Transformer-XL。原有 81 点通用解码器不参与这两项损失。

| 辅助任务 | 预测依据 | 训练标签和损失 |
| --- | --- | --- |
| 四足高程 | 新帧的记忆读出，10 Hz | 在动作执行前，以四个真实足端为中心，朝向与机身航向一致，各取 9×9 个点，间距 2.5 cm。用地面以上高度监督，5 cm 为一个输出单位，Smooth L1 转折点为 1 cm，高于 5 mm 的格点权重为 4。按有效新帧归一化。 |
| 接触风险 | 最近一次记忆读出与当前本体，50 Hz | 预测下一个 20 ms 控制周期内任一部位是否与玩具发生超过 0.5 N 的接触。真实标签涵盖全部五个物理子步，持续接触也计入。冻结的 ContactRisk 根据实际执行的这段运动计算软标签。用混合标签计算二元交叉熵，按有效控制步归一化。 |

教师接管和学生接管都按实际执行的动作生成接触标签。教师软标签占比为 `0.25 × ContactRisk.mix()`，其余为仿真实测。教师缺少风险头或尚未积累足够正负样本时，用纯实测标签。学生预测的是单步风险，这个分数没有被用作奖励或动作修正。

新训练默认损失为 `关节角 + 里程计 + 0.02 × 地形损失 + 0.05 × 风险 BCE`。这两个系数是实验初值。可分别用 `--terrain-weight 0` 和 `--risk-weight 0` 关闭，两者都为零时恢复旧目标。续训自动沿用存档的设置，旧存档继续使用原损失。改动权重时请用新的训练目录。

看日志时，将 `terrain_mae_cm` 与单看凸起格点的 `terrain_raised_mae_cm` 一起比较。没有凸起样本时省略后者。`terrain_frames`、`terrain_raised_cells` 给出样本量。`risk_contact_rate`、`risk_predicted_rate` 和 `risk_brier` 均以真实接触为基准，`risk_teacher_fraction` 表示本轮软标签实际混合系数。用相同留出布局、同档玩具数和相同预算对比两项均关闭、单项启用和双项启用时的学生独立表现。

## 训练与独立验证

```bash
export TEACHER="$C_TEACHER"  # 可换为上一步选出的冻结存档
./t1.sh lab toys-distill --toy-root "$TOY_ROOT" --teacher "$TEACHER" \
  --num-envs 256 --steps 32 --batch-envs 32 --until 50000 \
  --out runs/cat_student
```

默认 paper 模型、Adam 1e-4、每 100 轮换地图并重置记忆，种子从 31517 开始，每 100 轮及首末轮存盘。前 250 轮由教师执行。之后 1250 轮线性降低非固定环境中新回合选择教师的概率，每回合只由一方控制。学生接管后教师仍在学生实际访问的状态上给出监督。初始参数是试验起点，未在目标 GPU 调优。显存紧张先减小 `--batch-envs`，保留完整时序。吞吐看 `sample_s`、`update_s`、`steps_per_second`，计时不含建场与存盘。CUDA Graph 用于物理，学生更新走 FMN 的 packed 序列回放。

- `dr_resolved.json` 记录首个场景的物理参数读回、相机随机域和资产指纹。
- `metrics.jsonl` 和 TensorBoard 记录角度 MAE/RMSE、里程计损失、实际教师控制比例。角度误差涵盖所有有效带标签状态。`student_only` 只计学生独立完成的回合，分母为零时不显示成功率。
- `latest.pt` 含学生和优化器，开启辅助监督时另存训练头。`student.pt` 供独立推理，不包含新增的训练头及任何标签。两者均无教师网络参数。重新启动会重建当前地图的仿真状态和记忆，保留轮次、优化器、课程等级、未结算样本、连续达标数、换图和接管进度。续训沿用同一配置、XML 和教师文件。

```bash
./t1.sh lab toys-distill --toy-root "$TOY_ROOT" --teacher "$TEACHER" \
  --resume runs/cat_student/latest.pt --until 50000
./t1.sh lab toys-distill --toy-root "$TOY_ROOT" --eval-student runs/cat_student/student.pt \
  --seed 980001 --layouts 3 --toys 64 --num-envs 256 --out runs/student_holdout
./t1.sh lab toys-distill --toy-root "$TOY_ROOT" --eval-teacher --teacher "$TEACHER" \
  --seed 980001 --layouts 3 --toys 64 --num-envs 256 --out runs/teacher_holdout
```

最终对比用独立于选教师的种子。再换 16、32 个玩具分别测试，给每次评估一个新目录。检查碰撞指标的同时看摔倒、出界、超时和总体到达率，防止学生靠停步减少触碰。

## 从观测到执行

| 数据 | 用途 |
| --- | --- |
| 10 Hz 前向 ToF | 在同一 Toy 地图上对地面、箱、球、圆柱和胶囊求交，288×190 光轴深度降到 72×42。仅新帧更新视觉 token |
| 50 Hz 本体 44 维 | 机身角速度、投影重力、12 关节角相对站姿、12 关节速度、上次下发的 12 个归一化目标、相位正弦和余弦 |
| 5 维航点 | 航向坐标中的 x、y，航向误差的正弦和余弦，剩余秒数。部署时须由上层提供 |
| 学生 | FMN CNN、GRU 里程计、40 个近时和 160 个旧记忆位置。只保留固定姿态偏置和常数缩放，输出受关节和执行器限位保护的角度 |
| 教师 | 同一次传感器采样、教师专用地形与落点计划。用下一控制时刻的最终目标角做标签，取在指令延迟之前 |
| 优化 | 角度 Smooth L1 在限幅前计算，避免超限丢失纠正梯度。里程计另用真实相邻位姿变化和累计轨迹误差监督。真实位姿只用于渲染、命令生成和监督，不拼入学生本体输入。重置切断记忆，数值异常环境整段剔除 |

控制顺序为 FL、FR、RL、RR，每腿 HIP_ROLL、HIP_PITCH、KNEE，单位 rad。后轮被动。仿真每个控制周期执行 5 个 4 ms 物理步。沿用 Toy deploy 的连杆质量惯量、附加载荷、质心、摩擦、PD、关节被动项、初始化、扰动、反馈噪声和延时。指令延时为 0、8、12、16、20 ms，反馈延时为 0 或 20 ms。V25 相机每回合采样外参偏差、尺度、噪声、延迟和缺失，重扰动在每环境 30,000 个控制步内升满，评估用完整强度。`--vision-dr off` 只关相机扰动。随机域为仿真假设，尚未做硬件标定。

独立控制器使用 FMN 包，不需要 Toy 源码、WM、FPM、特权地形或 IK。以下仅计算目标角，不连接执行器。

```python
from forget_me_not.t1.distill_policy import JointController
ctrl = JointController.from_checkpoint("runs/cat_student/student.pt", device="cpu")
ctrl.reset(phase=0.)
# 每 20 ms 调用。只在新深度帧到达时传入图像和同一时钟的采集时间。
angles_rad = ctrl.step(time_s=now, omega=gyro_body, gravity=projected_gravity,
                       q=leg_q, qd=leg_qd, command=waypoint_5,
                       depth_m=frame_or_none, depth_time_s=exposure_or_none)
```
