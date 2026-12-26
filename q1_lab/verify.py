"""Run short, isolated CPU trials through the registered Q1 Gym environments."""

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import traceback

from . import IDS, make_cfg
from .family import FAMILY


def _require(condition, message):
    if not bool(condition):
        raise AssertionError(message)


def _check_observations(obs, num_envs, camera):
    import torch

    from q1_core.contract import ACTOR_SHAPES
    from .mdp import CRITIC_SHAPES

    _require(set(obs) == {"policy", "critic"}, "expected separate policy and privileged observation groups")
    for name, contract in (("policy", ACTOR_SHAPES), ("critic", CRITIC_SHAPES)):
        _require(set(obs[name]) == set(contract), f"unexpected {name} fields: {set(obs[name]) ^ set(contract)}")
        for key, shape in contract.items():
            value = obs[name][key]
            _require(value.shape == (num_envs, *(shape or (camera.height, camera.width))),
                     f"unexpected {name}/{key} shape {value.shape}")
            _require(value.device.type == "cpu" and value.dtype == torch.float32 and torch.isfinite(value).all(),
                     f"invalid {name}/{key} tensor")

    policy = obs["policy"]
    image = policy["depth"]
    good = image != 0
    _require(((image[good] >= camera.near) & (image[good] <= camera.far)).all(), "depth outside optical Z limits")
    torch.testing.assert_close(policy["valid"][:, 0], good.flatten(1).any(dim=1).float(), rtol=0, atol=0)
    torch.testing.assert_close(policy["imu"][:, 3:].norm(dim=1), torch.ones(num_envs), rtol=0, atol=2e-5)


def _check_reset(env, obs, rows):
    import torch

    from q1_core.contract import NOMINAL
    from .mdp import state
    from .robot import STAND_HEIGHT

    policy = obs["policy"]
    robot = env.scene["robot"]
    batch = state(env)
    root = robot.data.root_link_pose_w.torch[rows]
    expected_pos = batch.origin[rows].clone()
    expected_pos[:, 2] += batch.bank.spawn[batch.lane[rows]] + STAND_HEIGHT
    torch.testing.assert_close(root[:, :3], expected_pos, rtol=0, atol=1e-6)
    torch.testing.assert_close(root[:, 3:], root.new_tensor([0., 0., 0., 1.]).expand_as(root[:, 3:]), atol=1e-6, rtol=0)
    torch.testing.assert_close(policy["q"][rows], root.new_tensor(NOMINAL).expand(len(root), -1), rtol=0, atol=1e-6)
    torch.testing.assert_close(policy["imu"][rows], root.new_tensor([0., 0., 0., 0., 0., -1.]).expand(len(root), -1),
                               rtol=0, atol=2e-6)
    for field in ("action", "age", "dq"):
        _require((policy[field][rows] == 0).all(), f"reset retained policy {field}")
    _require((env.episode_length_buf[rows] == 0).all(), "reset retained episode length")


def _check_partial_reset(env, obs):
    import torch

    robot = env.scene["robot"]
    saved = {name: {key: value[1:].clone() for key, value in group.items()} for name, group in obs.items()}
    length = env.episode_length_buf[1:].clone()
    root = robot.data.root_link_pose_w.torch[1:].clone()
    obs, _ = env.reset(env_ids=torch.tensor([0]))
    _check_reset(env, obs, slice(0, 1))
    torch.testing.assert_close(env.episode_length_buf[1:], length, rtol=0, atol=0)
    torch.testing.assert_close(robot.data.root_link_pose_w.torch[1:], root, rtol=0, atol=0)
    for name, group in saved.items():
        for key, value in group.items():
            torch.testing.assert_close(obs[name][key][1:], value, rtol=0, atol=0,
                                       msg=f"partial reset modified {name}/{key} in other worlds")
    return obs


def _run_steps(env, steps, camera, terrain_shapes):
    import torch

    from q1_core.contract import DT, FRAME_STRIDE, JOINTS, NOMINAL
    from q1_core.prepare import FOOT_BODIES

    batch = env.num_envs
    robot = env.scene["robot"]
    contact = env.scene["contact"]
    _require(tuple(robot.joint_names) == JOINTS and not robot.is_fixed_base, "unexpected Q1 articulation")
    _require(tuple(env.reward_manager.active_terms) == ("stability", "navigation"), "unexpected reward terms")
    _require(env.step_dt == DT and env.physics_dt == 0.002, "unexpected control or physics period")
    foot_ids, names = contact.find_sensors(list(FOOT_BODIES), preserve_order=True)
    _require(tuple(names) == FOOT_BODIES, "unexpected sole contact sensor order")

    obs, _ = env.reset()
    _check_observations(obs, batch, camera)
    _check_reset(env, obs, slice(None))
    ray_z = torch.as_tensor(camera.rays(), dtype=torch.float32).norm(dim=-1)
    optical_z = env.scene["tof"].data.ray_distances.torch.reshape_as(obs["policy"]["depth"]) / ray_z
    usable = (optical_z >= camera.near) & (optical_z <= camera.far) & torch.isfinite(optical_z)
    torch.testing.assert_close(obs["policy"]["depth"], optical_z.masked_fill(~usable, 0.), rtol=1e-6, atol=1e-6)
    _require(usable.flatten(1).any(1).all(), "initial Newton ToF frame did not see the scene in every world")

    peak_q = peak_root_speed = 0.0
    peak_frame_change = torch.zeros(batch)
    peak_contact = torch.zeros(2)
    reward_total = torch.zeros(2)
    action = torch.linspace(-.06, .06, len(JOINTS)).expand(batch, -1).clone()
    fresh_frames = timeouts = terminations = 0
    timed_out = torch.zeros(batch, dtype=torch.bool)
    for index in range(steps + int(batch > 1)):
        previous_depth = obs["policy"]["depth"].clone()
        expected_ticks = env.episode_length_buf.clone() + 1
        sent_action = action.clone()
        obs, reward, terminated, truncated, extras = env.step(sent_action)
        torch.testing.assert_close(sent_action, action, rtol=0, atol=0, msg="Gym modified its input action tensor")
        _check_observations(obs, batch, camera)
        done = terminated | truncated
        _require(terminated.dtype == truncated.dtype == torch.bool and terminated.shape == (batch,),
                 "unexpected Gym termination shape or type")
        _require(not (terminated & truncated).any(), "transition marked terminal and timeout together")
        timeouts += int(truncated.sum())
        timed_out |= truncated
        terminations += int(terminated.sum())

        if done.any():
            _require("final_obs" in extras, "automatic reset did not return final observations")
            transition = extras["final_obs"]
            _check_observations(transition, batch, camera)
            _check_reset(env, obs, done)
            _require((expected_ticks[truncated] >= env.max_episode_length).all(), "early timeout")
        else:
            _require("final_obs" not in extras, "stale terminal observations on a live step")
            transition = obs
        torch.testing.assert_close(env.episode_length_buf[~done], expected_ticks[~done], rtol=0, atol=0)

        channels = extras["reward_channels"]
        _require(channels.shape == (batch, 2) and torch.isfinite(channels).all(), "invalid reward channels")
        torch.testing.assert_close(reward, channels.sum(dim=1), rtol=1e-6, atol=1e-6)
        reward_total += channels.sum(dim=0)
        policy = transition["policy"]
        torch.testing.assert_close(policy["action"], action, rtol=0, atol=0, msg="transition lost its action")
        expected_age = (expected_ticks % FRAME_STRIDE).float() * DT
        torch.testing.assert_close(policy["age"][:, 0], expected_age, rtol=0, atol=2e-7)
        held = expected_age > 0
        torch.testing.assert_close(policy["depth"][held], previous_depth[held], rtol=0, atol=0,
                                   msg="ToF changed between exposures")
        if (~held).any():
            fresh_frames += int((~held).sum())
            change = (policy["depth"][~held] - previous_depth[~held]).abs().amax(dim=(1, 2))
            peak_frame_change[~held] = torch.maximum(peak_frame_change[~held], change)

        # Contact histories are cleared for rows that have already auto-reset.
        normal = contact.data.net_normal_forces_w_history.torch[~done][:, :, foot_ids, 2]
        if normal.numel():
            if index == 0:
                filled = (normal > 0).any(dim=2).sum(dim=1)
                _require((filled > 1).all(), "contact history was sampled only once per action")
            peak_contact = torch.maximum(peak_contact, normal.amax(dim=(0, 1)))
            torch.testing.assert_close(transition["critic"]["critic"][~done, 4:6], (normal.mean(1) > 3.).float(),
                                       rtol=0, atol=0)
        peak_q = max(peak_q, float((policy["q"] - torch.as_tensor(NOMINAL)).abs().max()))
        peak_root_speed = max(peak_root_speed, float(transition["critic"]["critic"][:, :3].norm(dim=1).max()))
        _require(torch.isfinite(robot.data.body_link_pose_w.torch).all(), "non-finite Newton link poses")

        if index == 0 and batch > 1:
            _require(not done.any(), "could not exercise partial reset before an automatic reset")
            obs = _check_partial_reset(env, obs)

    _require((peak_contact > 3.).all(), f"expected positive upward contact on both soles, got {peak_contact.tolist()}")
    _require(peak_q > 1e-4 and peak_root_speed > 1e-4, "no physical joint or root motion")
    _require(timed_out.all(), f"expected automatic timeout in every world, got {timed_out.tolist()}")
    if steps >= FRAME_STRIDE:
        _require(fresh_frames >= batch and (peak_frame_change > 1e-6).all(), "missing fresh ToF image after reset")

    return dict(
        terrain_colliders=terrain_shapes, automatic_timeouts=timeouts, terminations=terminations,
        partial_reset_checked=batch > 1, positive_sole_peak_n=[round(float(x), 2) for x in peak_contact],
        max_joint_motion_rad=round(peak_q, 5), max_root_speed_m_s=round(peak_root_speed, 5),
        initial_depth_valid_fraction=round(float(usable.float().mean()), 4), fresh_frames=fresh_frames,
        max_depth_change_m=round(float(peak_frame_change.max()), 5),
        reward_channel_sum=[round(float(x), 5) for x in reward_total],
    )


def _run_task(task, args, camera, cache_dir):
    import gymnasium as gym
    from isaaclab.app import launch_simulation
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab_newton.physics import NewtonManager
    from newton import ShapeFlags

    cfg = make_cfg(task, model_path=args.model, device="cpu", dr=False, seed=args.seed, level=args.level,
                   num_envs=args.num_envs, variants=args.variants, camera=camera, max_steps=args.steps,
                   cache_dir=cache_dir)
    with launch_simulation(cfg, launcher_args={"device": "cpu", "device_explicit": True}):
        wrapped = gym.make(IDS[task], cfg=cfg)
        try:
            env = wrapped.unwrapped
            _require(isinstance(env, ManagerBasedRLEnv), "Gym did not instantiate ManagerBasedRLEnv")
            manager = env.sim.backend_manager
            _require(isinstance(manager, NewtonManager) and env.device == "cpu", "Gym is not running CPU Newton")
            model = manager.backend.model
            terrains = sum(any(node.startswith("Ground_") for node in label.split("/"))
                           for label, flags in zip(model.shape_label, model.shape_flags.numpy(), strict=True)
                           if flags & ShapeFlags.COLLIDE_SHAPES)
            expected = args.num_envs * sum(name.startswith("Ground_") for name in vars(cfg.scene))
            _require(terrains == expected and terrains >= args.num_envs,
                     f"Newton imported {terrains} terrain colliders, expected {expected}")
            return _run_steps(env, args.steps, camera, terrains)
        finally:
            wrapped.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=tuple(IDS), action="append", help="task to verify; defaults to all tasks")
    parser.add_argument("--model", type=Path, help="external Q1 V3 XML, defaults to Q1_MODEL")
    parser.add_argument("--cache-dir", type=Path, help="directory for the generated local USD")
    parser.add_argument("--report", type=Path, help="save the per-task JSON lines to this file")
    parser.add_argument("--level", type=int, default=1)
    parser.add_argument("--width", type=int, default=48)
    parser.add_argument("--height", type=int, default=32)
    parser.add_argument("--steps", type=int, default=6, help="episode horizon in control steps (at least two)")
    parser.add_argument("--num-envs", type=int, default=2)
    parser.add_argument("--variants", type=int, default=1)
    parser.add_argument("--seed", type=int, default=27)
    args = parser.parse_args()
    if args.steps < 2 or min(args.variants, args.num_envs) < 1:
        parser.error("verification requires at least two steps and positive environment and lane counts")
    if args.model is None and not os.environ.get("Q1_MODEL"):
        parser.error("set Q1_MODEL or pass --model for the external Q1 V3 XML")

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["NVIDIA_VISIBLE_DEVICES"] = "none"
    os.environ.setdefault("OMP_NUM_THREADS", "1")

    import torch
    from q1_core.contract import Camera

    _require(not torch.cuda.is_available(), "CPU verification requires CUDA to be hidden before Torch initializes")
    camera = Camera(width=args.width, height=args.height)
    tasks = args.task or tuple(IDS)
    failures = 0
    with ExitStack() as stack:
        report = stack.enter_context(args.report.open("w", encoding="utf-8")) if args.report else None
        cache_dir = args.cache_dir or Path(stack.enter_context(TemporaryDirectory(prefix="q1-lab-verify-")))

        def emit(record):
            line = json.dumps(record, ensure_ascii=False, allow_nan=False)
            print(line, flush=True)
            if report:
                print(line, file=report, flush=True)

        for task in tasks:
            begin = time.monotonic()
            record = dict(family=FAMILY, task=task, gym_id=IDS[task], level=args.level, num_envs=args.num_envs,
                          horizon=args.steps, variants=args.variants, seed=args.seed, camera=[args.width, args.height])
            try:
                record.update(_run_task(task, args, camera, cache_dir), status="passed")
            except Exception as error:
                failures += 1
                record.update(status="failed", error=f"{type(error).__name__}: {str(error).strip().splitlines()[0]}"
                              if str(error).strip() else type(error).__name__)
                traceback.print_exc()
            emit(dict(record, seconds=round(time.monotonic() - begin, 2)))
        emit(dict(family=FAMILY, passed=len(tasks) - failures, failed=failures))
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
