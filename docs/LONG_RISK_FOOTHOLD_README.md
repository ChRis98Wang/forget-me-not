# LoNG-Risk-Foothold (`feat/long-risk-foothold`)

面向 `ChRis98Wang/forget-me-not`（基于 `t1-fmn-precision-walk` 切出） 的精准落足 + 碰撞 Risk 融合训练分支包。

## 1. 核心改动（针对精准落足点）

- **走廊约束**：`route_guard_enabled: true`，禁止绕边投机，迫使策略在密集玩具间精确选点落足。
- **3 cm 局部高程输入**：保持 `40×30` 形状不变，缩紧为 `x ∈ [-0.36, 0.84] m`、`y ∈ [-0.45, 0.45] m`。
- **双通道 SRU Decoder (`toy_risk_field.py`)**：同时输出 `[height, toy_risk_prob]`，边缘阈值下调至 `1.5 cm / 3.0 cm`，并在 `0.81 m` ToF 盲区内给予连续 EDT 真值特权监督。
- **零参数膨胀 + Detached 12D 注入**：前足 $3\times 3$ / 后轮 $5\times 3$ 固定池化，采样 `(p_i, ∂_x p_i, ∂_y p_i)` 经零初始化残差层注入 Actor，并在稳定通道（`γ=0.95`）加入 `foothold_edt_shaping_weight: 0.35`。
- **统一评估口径**：内置与 `FMN-V7-RiskField-Foothold` 完全一致的 `long_t1/isaac/eval_unified_foothold.py`。

## 2. 本地建分支与验证

```bash
git checkout t1-fmn-precision-walk && git pull
git checkout -b feat/long-risk-foothold
unzip -o LoNG-RiskField-Foothold.zip
PYTHONPATH=. python3 -m unittest discover -s tests -p "test_toy_task.py" -v
python -m long_t1.isaac.toy_train --config configs/toy_isaac.yaml --num-envs 1024 --device cuda:0
```
