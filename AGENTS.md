# T1 多卡训练操作指南

## 全向精准落足 · 本地 4090

V8 用 `precision-walk-v8` 从零启动，保留 V7 奖励、动态网格、轮迹和倒走课程。按[首碰风险与慢启动](PRECISION_WALK.md)检查新帧上的整机首碰预测、接入窗口和同权重消融。只恢复同版存档，保留已有训练。后轮轴仍为被动阻尼，配对干预仅用于离线 MuJoCo。

V7 独立入口 `precision-walk-v7`。按[动态落足和倒走课程](PRECISION_WALK.md)先做 `lab smoke precision-walk-v7`，再从空目录用 `--fresh`、L0、256 × 64、20 GiB 软预算验证实际规模，续训只用同版存档。V5、V6 原样保留。用 `eval-precision --audit-footholds` 在同一轨迹比较固定与动态覆盖，分开报告覆盖率、首碰前预警与双程无碰通过率。后轮轴保持被动阻尼。

V6 用 `precision-walk-v6` 从零训练。独立空目录，首次 `--fresh`，L0、256 × 64、20 GiB 软预算。只续训本次 V6 存档。按[精准落足说明](PRECISION_WALK.md)核对几何概率、历史回查、200 ms 物理接触预测与真实无碰成功率，分开报告。保留已有 V3–V5。

V5 显式落足记忆独立使用 `precision-walk-v5`，沿用 V4 奖励。迁移、预检和同权重对照见[精准落足说明](PRECISION_WALK.md)。V4 到 V5 用新目录和 `--init-from`。核对 `foothold_memory`、候选覆盖、风险召回、净空和双程无碰。确认满库后的有效帧数再比较长期筛选。

当前分支 `t1-fmn-precision-walk`。仅在用户要求启动时，按[精准落足说明](PRECISION_WALK.md)核对显卡、进程和独立输出目录。V4 用 `./t1.sh lab smoke precision-walk-v4`，再用 `./t1.sh lab precision-walk-v4 --fresh --num-envs 256 --iterations 40 --timing-every 5` 验证实际负载，通过后同目录去掉 --fresh 并用 --until 50000。首轮核对 omni_footprint_v4、spatial_toys、L0、256 × 64 和 20 GiB 软预算。报告有效更新、吞吐、device_sample_max_mib 和 device_peak_estimate_mib。课程按航点段计分，保留固定种子双程无碰评测。已有 V1–V3 续训保留原入口和原奖励，禁止混用不同版本输出目录。下文仅用于旧任务。

## Isaac Lab 3.1 玩具 FMN V3

使用 `t1-toy-fmn` 分支的 [Lab 五点启动与验收](TOY_FMN.md)。已有训练只读核对，不自动停止或占用同一卡。已分配空闲卡后在独立检出里先运行 `./t1.sh lab smoke toys-fmn`。通过后用 `./t1.sh lab toys-fmn --fresh --iterations 40 --timing-every 5` 测正式负载。默认 20 GiB 软预算、1024 × 64、4 × 2、L4 下限、五维航点、前进上限 1.0 m/s。比较热身后 8/8 有效更新比例和含落盘 2 秒达标轮数，再在相同目录用 `./t1.sh lab toys-fmn --until 50000 --timing-every 20` 续训。普通 `lab toys` 仍为旧策略。MJX 存档只能跨引擎迁移权重，不能跨引擎续训。

## 原 MJX 玩具往返 FMN

当前分支为 `t1-toy-fmn`。新任务按 [TOY_FMN.md](TOY_FMN.md) 执行，入口 `./t1.sh toys-fmn`，五维 TGI 航点，新任务默认 512 步整段重放。先确认已分配设备和进程占用。保留运行中的基线，独立检出和输出。本次从零训练用 `./t1.sh toys-fmn --fresh --start-level 4 --toy-corridor --engine mjx-warp --out runs/t1_toys_fmn_v3_l4 --until 50000`，不传 `--init-from` 或 `--resume`。确认 `fmn_toys=true`、`critic_memory_tag=true_step`、`toy_objective=footprint_v3`，初始 L4 和首轮 `toy_count=16`。记录每轮样本量与峰值显存。L0 仍是 4 个玩具，请对齐等级做效果对比。仅同目录 v3 续训去掉 `--fresh`，保留已保存的课程进度。监控器从本分支启动，比较同样本量的无碰进入回程率、无碰进入后的成功率、摔倒和出界。以下旧分卡表只供定位历史实验。

**已有 FMN V3 加速续训**用 [TOY_FMN.md](TOY_FMN.md) 的加速步骤。核对原卡、分支、实际输出路径和存档，保留同一任务的训练超参数。不要把当前 512 环境 × 128 步覆盖成新任务默认配置。原进程正常退出后再带 `--resume "$OUT/latest.pt" --batch-envs auto` 续训。检查 `batch_tuned` 和 `batch_envs_next`，选档完成后比较采样、更新、总吞吐、显存和 KL。仅改代码时不要停止或另开任务。

## Isaac Lab 独立训练

以下是基线分支 `isaaclab-3.1` 的独立部署说明。下方老分支的入口、目录和分卡表只用于原有 MJX 训练。Lab 训练按 [LAB31.md](LAB31.md) 选择任务和独立目录，先核对用户分配、当前占用及同名任务。不要复用 MJX 输出目录，不改系统驱动。

执行 `./t1.sh lab doctor`。Linux x86_64 驱动低于 595.58.03 时仅允许在 580.65.06 及以上用 `install --experimental-580` 测试。将 CUDA_VISIBLE_DEVICES 限定到已分配的空闲 GPU 后，按下表分别验证目标任务。预检失败时记录驱动版本、报错和任务参数。训练运行中只读查看指标。比较采样方案时，分别记录 lab_tof、vision_ramp、课程等级、成功率、触碰、吞吐和显存。

### 五点航点对照实验

在独立的 Lab 检出目录中操作。以下分配供已获授权的启动任务使用。按 GPU UUID 核实物理卡号和占用，每个进程只暴露表中对应的一张卡。已有 MJX-Warp 任务继续运行，更新代码不会转换它们的引擎。

| 物理 GPU | 五点任务 | 短测 | 首次正式训练 |
| --- | --- | --- | --- |
| 2 | 连续上下楼往返 | `./t1.sh lab smoke bridge` | `./t1.sh lab bridge --fresh --until 50000` |
| 7 | 玩具往返 | `./t1.sh lab smoke toys` | `./t1.sh lab toys --fresh --until 50000` |

每项先看对应的 `PASS T1 Lab` 和 `waypoint`，再确认正式规模的显存余量。两路默认各 1024 环境，使用 V25 增强扰动，输出分别为 `runs/t1_lab31_bridge`、`runs/t1_lab31_toys`。如短测用了 `--no-lab-graph`，正式命令也要带上。首次对照从随机权重开始，已有同配置 Lab 检查点时去掉 `--fresh` 续训。旧 MJX 权重只可用 `--init-from` 迁移到新目录。保留初始权重来源、课程等级、总样本数和视觉模式，区分玩具到达率与无碰撞往返成功率。

**楼梯在首个存档前因 EPA 溢出中断时**，先查看 [Lab 故障恢复](LAB31.md#epa-溢出与存档恢复)。若原目录只有日志，保留它，在新的空目录从零训练，例如为楼梯正式命令追加 `--out runs/t1_lab31_bridge_epa64`。已有修复版检查点则用同目录去掉 `--fresh` 续训。按原分配只处理故障任务。在 1024 环境下观察至少 20 轮，检查 `latest.pt`、`numeric_reset`、`epa_reset` 和 `numeric_faults.jsonl`，不要用小批短测代替正式规模验证。

## 原有 MJX 训练

以下适用于 `t1-stairs-velocity` 分支的 AI Agent。先判断用户要监控、启动、续训还是迁移。只要求监控或配置网页时，直接看最后一节，无需启动或重启训练。

## 1. 核对分配

下表是**候选方案**，不代表实时占用，也不授权启动。按用户指定的主机和卡号执行。已在正确运行的任务直接复用。若卡上有其他任务、同一任务已在另一张卡运行，或无法确认归属，跳过冲突项并报告，继续处理其余已授权项。不要自行换卡、停进程或清空目录。

| 物理 GPU | 任务 | 入口 | 示例输出目录 |
| --- | --- | --- | --- |
| 0 | 玩具往返 · 直接速度 | `toys-velocity` | `runs/t1_toys_velocity_1024` |
| 4 | 连续上下楼 · 五点 | `bridge --waypoint` | `../forget-me-not-challenges/runs/t1_bridge_waypoint_1024` |
| 6 | 玩具往返 · 五点 | `toys --waypoint` | `../forget-me-not-challenges/runs/t1_toys_waypoint_1024` |
| 7 | 连续上下楼 · 直接速度 | `stairs-velocity` | `runs/t1_bridge_velocity_1024` |

五点任务优先查原训练目录，按实际路径续训。不要在新仓库里重复启动同名任务。若 GPU 0 仍在跑旧单坡，或 GPU 7 仍在跑踏石，保留原进程。单坡 `stairs` 已退出训练入口。

## 2. 启动前检查

在目标服务器的仓库根目录执行。确认分支、代码版本、工作区和解释器，保留本地修改。若需更新已检出的分支，使用 `git pull --ff-only origin t1-stairs-velocity`。

```bash
hostname
pwd
git status -sb
git log -1 --oneline
tmux list-panes -a -F '#S #{pane_pid} #{pane_current_command} #{pane_current_path}'
nvidia-smi --query-gpu=index,uuid,pci.bus_id,name,memory.used,memory.free,utilization.gpu --format=csv
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_gpu_memory --format=csv
printf 'CUDA_VISIBLE_DEVICES=%s\n' "${CUDA_VISIBLE_DEVICES-未设置}"
export T1_PYTHON="${T1_PYTHON:-$PWD/../forget-me-not-mjx-warp/.venv-t1-mjx/bin/python}"
"$T1_PYTHON" --version
```

- 比对 GPU UUID、计算进程、显存、tmux、训练目录和最新日志。利用率瞬间为零不能证明卡空闲。共享存储还要排查其他主机的写入者。`.training.lock` 文件可长期存在，实际互斥由训练器的 `flock` 保证，禁止删锁绕过。
- 下方模板适用于可直接管理整卡的 Linux 主机。若调度器已限定设备，保留分配并核对 UUID，不覆盖调度器的掩码。只暴露一张卡时，训练进程统一用 **`--device cuda:0`**，即使主机物理卡是 7。容器内外编号可能不同。
- 使用实际 MJX 虚拟环境的绝对路径。新环境可在获分配的空闲卡上执行 `CUDA_VISIBLE_DEVICES="$UUID" ./t1.sh doctor --device cuda:0 --engine mjx-warp`，其中 `UUID` 取自上面的设备清单。

## 3. 单卡启动与续训

`--until 50000` 表示累计到第 50,000 轮。已达标的任务无需启动。`--iterations` 会追加轮数。按目标选择一种方式。

- **续训**用原目录的 `--resume "$out/latest.pt"`，保留优化器、课程和随机化配置。先核对地形、指令模式和当前轮次。如断点缺失，报告并保留目录。
- **直接速度从零训练**用空目录和 `--fresh`，默认 `paper`、1024 环境、64 步、`deploy` 物理随机化和 `v25` 视觉随机化。
- **迁移或新建五点任务**按 [T1.md](T1.md#五点往返与-v25-前向-tof) 选择新目录。五点快捷入口在没有断点时会尝试读取默认踏石权重，迁移时显式指定已核对的 `--init-from`。五点从零训练用 `server --challenge bridge` 或 `server --challenge toys` 配合 `--waypoint --fresh` 及文档中的完整参数。

在 Bash 中定义下方函数。默认只检查并打印命令。确认分配和启动意图后，**只在对应那一行末尾追加 `launch`**。训练变量直接传给 tmux 中的新进程，避免沿用旧会话的卡号。

```bash
t1_single_gpu() (
  set -eu
  gpu=$1 task=$2 out=$3 mode=$4
  session="t1-gpu${gpu}-${task}"
  command -v tmux >/dev/null || exit 2
  [[ $gpu =~ ^[0-9]+$ && -x $T1_PYTHON && -x ./t1.sh ]] || exit 2
  case "$task" in
    bridge|toys) args=("$task" --waypoint) ;;
    stairs-velocity|toys-velocity) args=("$task") ;;
    *) echo "任务入口不支持" >&2; exit 2 ;;
  esac
  case "$mode" in
    resume) [[ -s $out/latest.pt ]] || { echo "缺少 $out/latest.pt" >&2; exit 1; }
            args+=(--resume "$out/latest.pt") ;;
    fresh)  [[ $task == *-velocity ]] || exit 2
            if [[ -e $out ]]; then
              [[ -d $out ]] || exit 1
              prior=$(find -H "$out" -mindepth 1 -maxdepth 1 ! -name .training.lock -print -quit) || exit 1
              [[ -z $prior ]] || { echo "请选空目录，已有断点用 resume" >&2; exit 1; }
            fi
            args+=(--fresh) ;;
    *) exit 2 ;;
  esac
  if tmux has-session -t "=$session" 2>/dev/null; then echo "会话已存在 $session"; exit 1; fi
  if [[ -e $out/.training.lock ]]; then
    flock -n "$out/.training.lock" true || { echo "无法取得训练锁 $out" >&2; exit 1; }
  fi
  uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader) || exit 2
  [[ $uuid =~ ^GPU-[[:xdigit:]]{8}(-[[:xdigit:]]{4}){3}-[[:xdigit:]]{12}$ ]] || exit 2
  pids=$(nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader) || exit 2
  [[ -z $pids ]] || { echo "GPU $gpu 有计算进程或无法核实 PID $pids" >&2; exit 1; }
  cmd=(tmux new-session -d -s "$session" -c "$PWD" env
       "T1_PYTHON=$T1_PYTHON" CUDA_DEVICE_ORDER=PCI_BUS_ID "CUDA_VISIBLE_DEVICES=$uuid"
       "JAX_COMPILATION_CACHE_DIR=${JAX_COMPILATION_CACHE_DIR:-/tmp/forget-me-not-t1-jax-cache}"
       ./t1.sh "${args[@]}" --device cuda:0 --engine mjx-warp --until 50000 --out "$out")
  printf '%q ' "${cmd[@]}"; printf '\n'
  if [[ ${5:-check} == launch ]]; then "${cmd[@]}"; fi
)

# 示例均为预检。速度任务已有断点时把 fresh 改为 resume。
t1_single_gpu 0 toys-velocity runs/t1_toys_velocity_1024 fresh
t1_single_gpu 4 bridge ../forget-me-not-challenges/runs/t1_bridge_waypoint_1024 resume
t1_single_gpu 6 toys ../forget-me-not-challenges/runs/t1_toys_waypoint_1024 resume
t1_single_gpu 7 stairs-velocity runs/t1_bridge_velocity_1024 fresh
```

## 4. 验收与交接

1. 查看启动会话输出和本次 `config_<起始轮次>.json`，确认 `start`、`end`、`challenge`、`command_mode`、`stair_velocity`、`num_envs` 和 `out`。用 `runtime.host`、`pid`、`gpu_uuid` 或 `cuda_visible_devices` 对照主机上的 GPU 进程表。容器 PID 不一致时按 UUID 和进程命名空间复核。
2. 等待首次编译后，确认 `metrics.jsonl` 至少连续两轮的 `iteration` 和 `total_samples` 增长，检查 `tb/` 事件及保存周期后的 `latest.pt`。只有 tmux 会话或配置文件时，报告“启动中”。遇到异常先读报错，不要盲目重复拉起。
3. 每个任务汇报主机、物理 GPU、PID、任务、会话、输出目录、当前轮次/目标、课程等级、近期成功率和异常。受阻项列出原因。用户要求停止时，对核实过的目标训练进程发送一次 Ctrl+C，等当前更新结束并确认断点写入。

## 5. 只读监控

同机多个卡共用一个服务。默认看板突出活跃进程。用户要对比历史时，在“对比历史”按需勾选，服务无需重启。仅在确实需要预加载所有旧日志时使用 `--include-history`。更新看板代码后仅重启监控服务，保持训练进程运行。先检查现有服务。通过 SSH 转发 6007，在本机打开 [训练看板](http://127.0.0.1:6007)。

用户指定训练进度时，点击对应任务卡片的“选择轮次导出”，输入截止轮次并查看。核对实际截止轮次、统计区间、结束回合数和课程等级，使用“复制反馈”或“下载 TXT”交付。单轮数据、近 20/100/500 轮表现和课程晋级窗口分别解释。离线快照较早的点仅有采样值，需要精确反馈时查实时看板。缺失项保持未知，不能从总奖励推断某个奖励权重。

```bash
curl -fsS http://127.0.0.1:6007/api/summary | python3 -c 'import sys,json
data = json.load(sys.stdin)
print("扫描中", data.get("scanning"), "扫描异常", data.get("error"))
for r in data["runs"]:
    print(r["device"], r["name"], r["step"], r["status"], r.get("running"), r.get("writer_pid"))
for b in data.get("bindings", []):
    print(b["name"], b["plan"], b["verified"], b["issues"])'
```

`running` 和 `writer_pid` 反映本机同用户的训练写锁，远端或不同命名空间可能无法识别。仅有 `fresh` 表示近期有新日志。超过 30 分钟无更新且未发现本机写锁的目录默认跳过，`history` 代表计划指向未加载的历史目录，不据此启动新训练。

按 `bindings[].id` 关联 `runs[].id`。记录里 `verified` 仅表示完整 UUID 与计划匹配。关注 `mismatch`、`uuid_mismatch`、`shared`、`missing` 和 `ambiguous`，分别代表分配不符、UUID 不符、疑似共卡、缺少日志和同名任务。扫描中、设备未知或无计划时，不要据此宣布分配正确。若接口没有 `bindings`，检查监控版本，按需只重启监控服务。

若未运行，另开终端执行。没有分配计划时直接用 `./t1.sh monitor --logdir runs ../forget-me-not-challenges/runs ../forget-me-not/runs --port 6007`。若已确认计划，按实际分配修改下面的列表，在训练主机上把卡号和完整 UUID 一起交给看板。仅监控一张卡时保留该卡一项即可。

```bash
(
  set -eu
  plan=()
  for item in 0=t1_toys_velocity_1024 4=t1_bridge_waypoint_1024 \
              6=t1_toys_waypoint_1024 7=t1_bridge_velocity_1024; do
    gpu=${item%%=*}
    uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
    plan+=("$gpu@$uuid=${item#*=}")
  done
  ./t1.sh monitor --logdir runs ../forget-me-not-challenges/runs ../forget-me-not/runs \
    --port 6007 --gpu-plan "${plan[@]}"
)
```

`--gpu-plan` 对照计划和训练记录，不替换记录。仅给卡号的计划无法与仅有 UUID 的记录直接比对。发现偏差、缺少任务或无法比对时，核对目录、主机与 GPU 进程表。同名任务用看板上的完整相对名称。旧日志缺卡号时才用 `--gpu-map 4=t1_bridge_waypoint_1024` 手工标注已核实的卡号。两种参数都不会绑定、移动或启动训练。日志滞后不等于 GPU 空闲。

近期成功率按 `sum(successes) / sum(episodes)` 计算，尚无结束回合时标为缺数据。楼梯和玩具晋级要求连续两个完整课程窗口成功率均 ≥65%，默认每窗至少 2048 个结束回合。玩具只计零碰撞往返成功，单看抵达率或网页近 100 轮不能判断晋级。
