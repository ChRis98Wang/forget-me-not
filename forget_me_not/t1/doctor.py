"""Check dependencies, the selected PyTorch device and a headless T1 rollout."""

import argparse
import platform


def resolve_device(value):
    """Auto can fall back to CPU. An explicit CUDA request must be satisfied."""
    import torch

    if value == "auto":
        value = "cuda" if torch.cuda.is_available() else "cpu"
    if value == "cpu":
        return torch.device("cpu")
    if value != "cuda" and not (value.startswith("cuda:") and value[5:].isdecimal()):
        raise ValueError("Expected --device auto, cpu, cuda or cuda:N")
    if not torch.cuda.is_available():
        raise ValueError(
            f"{value} unavailable in torch {torch.__version__}. Check nvidia-smi, "
            "CUDA_VISIBLE_DEVICES and the cu128 installation, or use --device cpu."
        )
    index = torch.cuda.current_device() if value == "cuda" else int(value[5:])
    if index >= torch.cuda.device_count():
        raise ValueError(f"{value} requested, but only {torch.cuda.device_count()} CUDA devices are visible")
    return torch.device("cuda", index)


def check(request, engine="mujoco"):
    import mujoco
    import numpy as np
    import tensorboard
    import torch
    import yaml

    from .env import T1Env
    from .policy import T1Policy

    print(f"Python {platform.python_version()} | PyTorch {torch.__version__} | "
          f"MuJoCo {mujoco.__version__} | NumPy {np.__version__} | "
          f"PyYAML {yaml.__version__} | TensorBoard {tensorboard.__version__}")
    device = resolve_device(request)
    print(f"Physics {engine} | policy {device} (requested {request})")
    if device.type == "cuda":
        gpu = torch.cuda.get_device_properties(device)
        print(f"CUDA {torch.version.cuda} | {gpu.name} | {gpu.total_memory / 2**30:.1f} GiB")

    torch.set_num_threads(1)
    torch.manual_seed(0)
    if engine == "mjx-warp":
        from .train import Stream, collect, make_optimizer, update
        model = T1Policy().to(device)
        stream = Stream.start(model, 4, dict(terrain="stones", camera="tof_main", approach_m=.5),
                              42, engine=engine)
        try:
            print(f"MJX {stream.envs.model.impl} | {stream.envs.device} | compiling first step", flush=True)
            initial, batch = collect(model, stream, 11, compact=True)
            if batch["depth_frames"].device != device or len(batch["depth_frames"]) < 3:
                raise RuntimeError("Unexpected depth stream or device")
            metrics = update(model, make_optimizer(model, 1.e-4), initial, batch, 1, 2, packed=True)
            if not np.isfinite(list(metrics.values())).all():
                raise RuntimeError("Non-finite PPO metrics")
            print(f"OK | MJX-Warp | 4 worlds | 11 ticks | ToF | packed PPO loss {metrics['loss']:.5f}")
        finally:
            stream.envs.close()
        return
    env = T1Env(terrain="stones", seed=0, camera="legacy")
    obs = env.reset()
    with torch.inference_mode():
        model = T1Policy().to(device).eval()
        memory = model.initial(1)
        frames = 0
        for _ in range(6):
            frames += int(obs["fresh"])
            inputs = [torch.as_tensor(obs[k], device=device)[None]
                      for k in ("proprio", "command", "depth", "fresh")]
            action, memory, aux = model.act(*inputs, memory)
            if not (torch.isfinite(memory).all() and torch.isfinite(aux["step"]).all()):
                raise RuntimeError("Non-finite memory or odometry")
            obs, reward, terminated, truncated, _ = env.step(action[0].clamp(-1, 1).cpu().numpy())
            if terminated or truncated or not np.isfinite(reward):
                raise RuntimeError("Unexpected termination or non-finite reward")
        if frames != 2:
            raise RuntimeError(f"Expected 2 depth frames in 6 control ticks, got {frames}")
    print("OK | 6 control ticks at 50 Hz | 2 depth frames at 10 Hz | 12 leg actions | memory + odometry")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:N")
    parser.add_argument("--engine", choices=("mujoco", "mjx-warp"), default="mujoco")
    args = parser.parse_args()
    try:
        check(args.device, args.engine)
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"T1 preflight failed: {exc}\n")


if __name__ == "__main__":
    main()
