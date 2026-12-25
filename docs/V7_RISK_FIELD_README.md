# FMN-V7-RiskField-Foothold (`feat/v7-risk-field-foothold`)

面向 `ChRis98Wang/forget-me-not`（基于 `t1-fmn-precision-walk` V7 切出）的精准落足瘦身融合分支。

## 1. 与原 V7 / V8 的增删对照

- **已删除**：
  - V8 4 路 hip-roll 动作条件首接触头与严格 7 门控 `alpha` 慢启动（`+0.001/iter`）；
  - 硬 0/1 `4x7x7 @ 2 cm` 逐点 `footprint_safe()` 监督分支；
  - `footprint_tof.py` 单帧 4 个 veto 点的压缩瓶颈；
  - 200-slot Transformer-XL 重型显式地图查询（精简为 `16 + 16` 槽 + `32x24` 滚动证据栅格）。
- **已接入**：
  - `fmn_v7_risk/edt_risk_field.py`：4 通道 SE(2) warp 证据栅格 + FiLM Conv 预测连续玩具本体概率场（Soft BCE + 可见掩码）；
  - 零参数形态学膨胀（前足 `3x3` 圆盘 / 后轮 `5x3` 矩形）+ detached **12D `(p, dp/dx, dp/dy)`** 零初始化残差注入；
  - 保留 V7 被动后轮扫掠意识，升级为在膨胀后的后轮场上采样 **40 / 120 ms** 连续轮迹风险。

## 2. 运行单元测试

```bash
PYTHONPATH=. python3 -m unittest discover -s tests -p "test_v7_risk_field.py" -v
```

## 3. 统一评估口径

两分支共用完全一致的 `eval_unified_foothold.py`：12 级玩具数 `[4..96]`、评估种子 `[780001, 780002, 780003]`、`>0.5 N / 20 ms` 去抖碰撞统计、`light_touch_ok`（`<=2` 次且 `<=60 N`）、风险场 Brier / ECE / 距离带均值，以及 `0 / 2 / 5 cm` 里程计漂移下的前足与后轮召回率。
