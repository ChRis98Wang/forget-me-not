"""Run one frozen FMN joint student in Toy Lab and inspect its delivered ToF."""
import argparse
from collections import deque
from contextlib import ExitStack
import copy
import json
from pathlib import Path
import time

HELP = "Space pause/run   Right step   T ToF   V camera   R reset"


def options(argv=None):
    p = argparse.ArgumentParser(prog="./t1.sh lab toys-distill-play", description=__doc__)
    p.add_argument("--toy-root", type=Path, required=True, help="Toy C-DR Lab checkout")
    p.add_argument("--checkpoint", type=Path, required=True, help="FMN student.pt or latest.pt")
    p.add_argument("--robot-mesh-dir", type=Path, help="Original T1 STL directory if used by this student")
    p.add_argument("--device", choices=("cpu", "cuda:0"), default="cuda:0")
    p.add_argument("--lab-graph", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--toys", type=int, help="Default to the saved course level or config.toys")
    p.add_argument("--seed", type=int)
    p.add_argument("--vision-dr", choices=("off", "v25"), help="Default to the student's saved camera profile")
    p.add_argument("--tof", action=argparse.BooleanOptionalAction, default=True, help="Show ToF panel (T)")
    p.add_argument("--dump-tof", type=Path, help="Write one episode of aligned raw and policy depth to .npz")
    p.add_argument("--headless", action="store_true", help="Run one episode without opening a viewer")
    p.add_argument("--steps", type=int, help="Stop early without changing the episode deadline")
    p.add_argument("--once", action="store_true", help="Close the window at the end of one episode")
    p.add_argument("--camera", choices=("follow", "full", "top"), default="follow")
    p.add_argument("--paused", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--speed", type=float, default=1., help="Display speed only")
    a = p.parse_args(argv)
    if a.headless and a.paused:
        p.error("Cannot pause a headless run")
    if a.paused is None:
        a.paused = not a.headless
    if a.steps is not None and a.steps < 1:
        p.error("--steps must be positive")
    if not 0. < a.speed <= 10.:
        p.error("--speed must be in (0, 10]")
    if a.dump_tof and a.dump_tof.suffix != ".npz":
        p.error("--dump-tof requires a .npz file")
    if a.device == "cpu":
        a.lab_graph = False
    return a


def configuration(opts, ck):
    from .distill import _vision_geometry
    from .distill_course import Course, domain_mix, gait_name

    cfg = ck["config"]
    a = argparse.Namespace(**vars(opts), num_envs=1, out=None, eval=True, eval_teacher=False)
    if a.toys is None:
        a.toys = Course(**ck["course"]).toys if ck.get("course") else cfg.get("toys", 4)
    if a.seed is None:
        a.seed = cfg.get("seed", 0)
    if not 0 <= a.seed < 2**31 or not 0 <= a.toys <= 128:
        raise ValueError("Expected seed in [0, 2^31) and 0..128 toys")
    a.vision_dr = a.vision_dr or cfg.get("vision_dr", "v25")
    a.teacher_speed = cfg.get("teacher_speed", .2)
    a.student_gait = gait_name(a.teacher_speed, cfg.get("gait"))
    for key, default in (("sync_read", False), ("vision_seed_mode", "legacy"),
                         ("contact_cone", "pyramidal"), ("adaptive_speed", False),
                         ("toy_shapes", "classic"), ("progressive_dr", False),
                         ("progressive_timeout", False), ("finish_lead_m", 0.), ("fan_fov_deg", 60)):
        setattr(a, key, cfg.get(key, default))
    _vision_geometry(a, cfg)
    _, a.heavy_probability = domain_mix(a.toys, a.progressive_dr)
    return a


def snapshot(camera, row):
    """Copy metric optical Z on delivery, before the next in-place sensor write."""
    return dict(raw_m=camera.raw_image[0].cpu().numpy().copy(),
                policy_m=row["depth"][0].cpu().numpy().copy(),
                fresh=camera.preview_fresh, policy_fresh=bool(row["fresh"][0]),
                age_s=camera.preview_age_s)


def save_frames(path, frames, dt):
    import numpy as np
    from .tof_reduce import NEAR, FAR

    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{k: np.stack([row[k] for row in frames]) for k in frames[0]},
                        time_s=np.arange(len(frames)) * dt, near_m=NEAR, invalid_m=FAR)


def depth_rgb(z):
    """One shared log-depth scale. The 6 m sentinel is always black."""
    import numpy as np
    from .tof_reduce import NEAR, FAR

    stops = [.25, .55, 1., 2., 4., 6.]
    colors = [(255, 192, 74), (245, 239, 146), (67, 220, 190),
              (50, 141, 216), (66, 69, 163), (66, 34, 103)]
    valid = np.isfinite(z) & (z >= NEAR) & (z < FAR)
    values = np.log(np.where(valid, z, NEAR))
    rgb = np.stack([np.interp(values, np.log(stops), c) for c in zip(*colors)], -1).astype(np.uint8)
    rgb[~valid] = 0
    return rgb


def panel(frame):
    import numpy as np
    from PIL import Image, ImageDraw
    from tools.overlay import label, AQUA, AMBER, MUTED

    canvas = Image.new("RGB", (612, 288), "#0c1627")
    d = ImageDraw.Draw(canvas)
    label(d, (12, 10), "TOF   /   OPTICAL Z", AQUA, 14, True)
    flag = "NEW" if frame["fresh"] else "HOLD"
    label(d, (380, 10), f"{flag}    Exposure age {1000 * frame['age_s']:.0f} ms", AMBER, 13, True)
    for left, name, key in ((12, "V25  288 x 190", "raw_m"), (312, "Student  72 x 42", "policy_m")):
        z = frame[key]
        valid = (z < 6.).mean()
        label(d, (left, 35), name, size=13, bold=True)
        label(d, (left + 195, 35), f"{valid:5.1%} valid", MUTED, 12)
        image = Image.fromarray(depth_rgb(z)).resize((288, 190), Image.Resampling.NEAREST)
        canvas.paste(image, (left, 56))
    scale = np.geomspace(.25, 5.999, 180)[None, :]
    label(d, (12, 258), "0.25 m", size=12)
    canvas.paste(Image.fromarray(depth_rgb(scale)).resize((180, 9)), (65, 262))
    label(d, (253, 258), "6 m", size=12)
    d.rectangle((313, 260, 325, 272), fill="black", outline="#677589")
    label(d, (333, 258), "Invalid / no return", MUTED, 12)
    return canvas


def show(window, model, data, env, step, title, camera, changed, paused, frame):
    import mujoco
    import numpy as np
    from PIL import Image
    from tools.lab_play import mirror
    from tools.overlay import draw_waypoint
    from tools.sim_play import set_camera

    view = window.viewport
    size = (view.width, view.height) if view and view.width and view.height else None
    with window.lock():
        mirror(data, env.legs.state(), step, env.step_dt)
        mujoco.mj_forward(model, data)
        pos = data.qpos[:3]
        if changed:
            set_camera(window.cam, camera, pos, panel=frame is not None, viewport=size, half_width=env.legs.task.half_width)
        elif camera == "follow":
            window.cam.lookat[:] = pos + [.2, 0., -.13]
        window.user_scn.ngeom = 0
        x, y, yaw = env.legs.route[0, :3].tolist()
        draw_waypoint(window.user_scn, pos, target=(x, y), yaw=yaw, half_width=env.legs.task.half_width - .14)
    text = (title + f"\n{'PAUSED' if paused else 'RUN'}   {step}   {data.time:.2f} s"
            f"   X {pos[0]:.2f} m   vx {data.qvel[0]:.2f} m/s")
    grid, font = mujoco.mjtGridPos, int(mujoco.mjtFont.mjFONT_SHADOW)
    window.set_texts([(font, int(grid.mjGRID_TOPLEFT), text, ""),
                      (font, int(grid.mjGRID_BOTTOMLEFT), HELP, "")])
    if frame is None or not size or min(size) < 100:
        window.clear_images()
    else:
        image = panel(frame)
        scale = min(1.2, .42 * view.width / image.width, .33 * view.height / image.height)
        w, h = int(image.width * scale) // 4 * 4, int(image.height * scale)
        rect = mujoco.MjrRect(view.width - w - 10, view.height - h - 10, w, h)
        window.set_images((rect, np.asarray(image.resize((w, h), Image.Resampling.NEAREST))))
    window.sync()


def play(env, model, a, title):
    from .distill_rollout import Stream
    from .vision_dr import V25_RAMP_STEPS

    class LiveStudent(Stream):
        # Prepare precisely one action at the displayed pose. While paused,
        # reuse its exposure, memory state and command without advancing Lab.
        def prepare(self, tick):
            legs = self.env.legs
            self.pending = super()._student(legs, legs.policy_state(), tick)
            return self.pending[1]

        def _student(self, legs, measured, control_steps, *, state=None):
            command, self.pending = self.pending, None
            return command

    keys = deque()
    paused, camera, changed, visible = a.paused, a.camera, True, a.tof
    with ExitStack() as stack:
        window = None
        if not a.headless:
            import mujoco
            from tools.sim_play import CAMERAS, open_viewer

            display = copy.copy(env.sim.mj_model)
            data = mujoco.MjData(display)
            window = stack.enter_context(open_viewer(display, data, keys.append))
            print(HELP, flush=True)
        reset, episode = True, 0
        while window is None or window.is_running():
            start = time.monotonic()
            single = False
            while keys:
                key = keys.popleft()
                if key == 32:
                    paused = not paused
                elif key == 262:
                    paused = single = True
                elif key == ord("T"):
                    visible = not visible
                    changed = True
                elif key == ord("V"):
                    camera = CAMERAS[(CAMERAS.index(camera) + 1) % len(CAMERAS)]
                    changed = True
                elif key == ord("R"):
                    reset = True
            if reset:
                if episode:
                    env.reset()
                episode += 1
                env.begin_rollout(episode)
                stream = LiveStudent(env, None, model, a.seed, a.vision_dr,
                                     vision_seed_mode=a.vision_seed_mode, heavy_probability=a.heavy_probability)
                stream.camera.enable_preview()
                step, frames, prepared, reset = 0, [], False, False
            tick = V25_RAMP_STEPS + step
            if not prepared:
                obs = stream.prepare(tick)
                frame = snapshot(stream.camera, obs) if window or a.dump_tof else None
                prepared = True
            if window:
                show(window, display, data, env, step, title, camera, changed, paused, frame if visible else None)
                changed = False
                delay = .04 if paused else env.step_dt / a.speed
                time.sleep(max(0., delay - (time.monotonic() - start)))
                if paused and not single:
                    continue
            row = stream._step(tick, None)
            if a.dump_tof:
                frames.append(frame)
            step += 1
            prepared = False
            if not bool(row["done"][0]) and (a.steps is None or step < a.steps):
                continue
            info = env.legs.info
            reason = next((k for k in ("numeric_reset", "goal", "fall", "outside", "timeout")
                           if bool(info[k][0])), "truncated")
            result = dict(controller="student", iteration=a.iteration, seed=a.seed, toys=a.toys,
                          steps=step, seconds=step * env.step_dt, reason=reason,
                          toy_events=int(info["episode_toy_events"][0]),
                          peak_force_n=float(info["episode_peak_toy_force_n"][0]))
            if a.dump_tof:
                save_frames(a.dump_tof, frames, env.step_dt)
                result["dump_tof"] = str(a.dump_tof)
            print(json.dumps(result, allow_nan=False), flush=True)
            if a.once or a.headless or a.dump_tof:
                return result
            reset = True


def main(argv=None):
    opts = options(argv)
    from .distill import resolve_toy, read_student, _model_limits
    resolve_toy(opts.toy_root)
    import torch
    import warp as wp
    from .distill_env import scene

    torch.set_num_threads(2)
    wp.init()
    with ExitStack() as stack, torch.no_grad():
        if opts.device.startswith("cuda"):
            stack.enter_context(torch.cuda.device(opts.device))
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            stack.enter_context(torch.cuda.stream(stream))
            stack.enter_context(wp.ScopedStream(wp.stream_from_torch(stream)))
        stack.enter_context(wp.ScopedDevice(opts.device))
        model, ck = read_student(opts.checkpoint.expanduser())
        a = configuration(opts, ck)
        a.iteration = ck["iteration"]
        model.to(a.device).eval()
        torch.manual_seed(a.seed)
        env = scene(a, a.seed, a.toys, None)
        stack.callback(env.close)
        _model_limits(model, env.legs)
        title = f"FMN   #{a.iteration}   {a.student_gait}   {a.toys} toys   seed {a.seed}   {a.vision_dr}"
        print(title, flush=True)
        return play(env, model, a, title)


if __name__ == "__main__":
    main()
