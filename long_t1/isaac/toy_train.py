"""CLI entrypoint to train LoNG-Toy-T1-v0 with existing LoNG Horizon-Split PPO."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import yaml

from . import toy_register  # noqa: F401 - registers LoNG-Toy-T1-v0


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train LoNG-Toy-T1-v0 in Isaac Lab 3.0")
    parser.add_argument("--config", type=Path, default=Path("configs/toy_isaac.yaml"))
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--num-envs", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args(argv)

    with args.config.open("r", encoding="utf-8") as f:
        settings = yaml.safe_load(f)

    if args.seed is not None:
        settings.setdefault("train", {})["seed"] = args.seed
    if args.num_envs is not None:
        settings.setdefault("train", {})["num_envs"] = args.num_envs
    if args.device is not None:
        settings.setdefault("train", {})["device"] = args.device

    from ..train import run_training
    from .env import PPOAdapter
    from .toy_register import launch_toy

    seed = int(settings["train"]["seed"])
    with launch_toy(settings, seed) as env:
        adapter = PPOAdapter(env)
        run_training(adapter, settings)


if __name__ == "__main__":
    main()
