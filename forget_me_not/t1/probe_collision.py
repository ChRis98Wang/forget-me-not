"""Controlled CPU learnability probe for V6 geometric risk. No policy training.

One enhanced V25 exposure from an L4 field, followed by a synthetic 80 cm
translation. The current frame is completely obscured. The only informative
input is the old ToF map read from its FMN slot. Do not interpret the results
as actual contact predictions, closed-loop control or hardware calibration.
"""
import argparse
import json
from types import SimpleNamespace

import torch

from . import collision_risk as risk, foothold_memory as fm, precision_probe
from . import precision_walk, risk_metrics, spatial_tof
from .policy import T1Policy


@torch.no_grad()
def sample(count, seed, error_cm):
    z, xyz, yaw, field = precision_probe.l4_frames(count, seed, with_scene=True)
    _, scores = spatial_tof.foothold_grids(z)
    bank = torch.zeros(count, 200, fm.WIDTH)
    bank[:, 0] = fm.encode(scores)
    tags = torch.zeros(count, 3, 200)
    generator = torch.Generator().manual_seed(seed+275)
    theta = torch.rand(count, generator=generator) * (2*torch.pi)
    tags[:, 0, 0] = -.8 + theta.cos() * (error_cm*.01)
    tags[:, 1, 0] = theta.sin() * (error_cm*.01)
    weight = torch.zeros(count, 200)
    weight[:, 0] = 2.**(-40./160.)
    feet = fm.read(bank, None, tags, weight, fm.candidates("cpu"))
    # Only the label path gets to see the true pose, heading or layout.
    current = xyz.clone()
    current[:, :2] += .8 * torch.stack((yaw.cos(), yaw.sin()), 1)
    task = SimpleNamespace()
    precision_walk.init(task, "cpu", seed)
    layout = field.nearby(current[:, :2])
    labels = torch.cat([precision_walk.labels(task, current[i], yaw[i], layout[i], torch.arange(len(i)))
                        for i in torch.arange(count).split(16)])
    return feet, labels


def run(frames=256, steps=400, seed=42, error_cm=2.):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    model = T1Policy("small", "waypoint", "tof_v25")
    model.enable_spatial_toys()
    model.enable_foothold_memory()
    model.enable_collision_probability()
    training, test = (sample(frames, s, error_cm) for s in (seed, seed+10000))
    head = model.risk_head
    optimizer = torch.optim.Adam(head.parameters(), lr=.001)
    with torch.no_grad():
        censored = torch.full((1, 42*72), 6.)
        no_relief = torch.zeros(1, 27)
        blind = model.visual_features(censored, no_relief, torch.zeros(1, fm.POINTS))

    def predict(feet):
        base = blind.expand(len(feet), -1).clone()
        base[:, -fm.POINTS-27:-27] = feet
        return head(base, feet)

    @torch.no_grad()
    def evaluate(feet):
        prob = risk.probabilities(predict(feet))
        stats = risk_metrics.diagnostics(prob[:, None], torch.ones(frames, 1, dtype=torch.bool), test[1][:, None])
        return {k: float(stats[k]) for k in ("collision_brier", "collision_ece", "collision_prevalence",
                "collision_mean_prob", "collision_precision", "collision_recall", "margin_brier")}

    before = evaluate(test[0])
    valid = torch.ones(32, 1, dtype=torch.bool)
    for _ in range(steps):
        i = torch.randint(0, frames, (32,))
        logits = predict(training[0][i])
        loss = risk.loss(logits[:, None], valid, training[1][i, None])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return dict(kind="geometric_risk_only", frames_per_split=frames, seed=seed, train_steps=steps,
                error_cm=error_cm, before=before, learned=evaluate(test[0]),
                no_history=evaluate(torch.zeros_like(test[0])))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--frames", type=int, default=256)
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--error-cm", type=float, default=2.)
    args = p.parse_args()
    if min(args.frames, args.steps) <= 0 or args.seed < 0 or not 0 <= args.error_cm <= 50:
        p.error("Expected positive frames and steps, a nonnegative seed and 0..50 cm error")
    print(json.dumps(run(**vars(args)), allow_nan=False))


if __name__ == "__main__":
    main()
