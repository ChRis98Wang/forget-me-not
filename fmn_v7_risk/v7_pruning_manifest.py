"""Explicit V7/V8 pruning manifest & config validator for feat/v7-risk-field-foothold."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class V7PrunedPolicyCfg:
    # Pruned V8 / legacy bottlenecks (must stay False)
    enable_v8_hip_roll_head: bool = False
    enable_v8_seven_gate_alpha: bool = False
    enable_hard_4x7x7_footprint_safe: bool = False
    enable_4_veto_tof_compression: bool = False

    # Slimmed Transformer-XL memory slots (down from 200-slot heavy map)
    fmn_recent_slots: int = 16
    fmn_long_slots: int = 16

    # Active precision-foothold risk modules
    enable_continuous_edt_risk_field: bool = True
    enable_dense_rolling_evidence_grid: bool = True
    enable_anisotropic_foot_wheel_dilation: bool = True
    enable_detached_12d_risk_grad_injection: bool = True
    enable_rear_wheel_swept_risk_40_120ms: bool = True
    perception_warmup_iters: int = 200

    def validate(self) -> None:
        if self.enable_v8_hip_roll_head or self.enable_v8_seven_gate_alpha:
            raise ValueError("V8 4-way hip-roll head and 7-gate alpha slow-start must remain pruned.")
        if self.enable_hard_4x7x7_footprint_safe:
            raise ValueError("Hard 0/1 4x7x7 footprint_safe head must remain pruned in favor of EDT Risk Field.")
        if self.enable_4_veto_tof_compression:
            raise ValueError("4-veto-point ToF bottleneck must remain disabled; use dense 10 Hz projection.")
        if (self.fmn_recent_slots + self.fmn_long_slots) > 64:
            raise ValueError("FMN slot budget exceeded slimmed target (<= 64 total slots).")
