"""Import once to register the Q1 Isaac Lab tasks with Gymnasium."""
import gymnasium as gym

from q1_core.registry import TASKS
from .family import FAMILY

IDS = {name: f"Isaac-Q1-{'FMN' if FAMILY == 'fmn' else 'LoNG'}-{name.replace('_', '-')}-v0"
       for name in TASKS[FAMILY]}


def make_cfg(task, **kwargs):
    from .config import build
    return build(task, **kwargs)


def _entry(task):
    # Isaac Lab resolves the source with inspect.getfile before calling a factory.
    def factory():
        return make_cfg(task)
    return factory


for name, gym_id in IDS.items():
    gym.register(id=gym_id, entry_point="isaaclab.envs:ManagerBasedRLEnv",
                 disable_env_checker=True, kwargs={"env_cfg_entry_point": _entry(name)})
