"""Manager terms. Advance the shared snapshot once, before auto-reset."""
import torch
from isaaclab.managers import ActionTerm, ActionTermCfg, CommandTerm, CommandTermCfg
from isaaclab.utils import configclass

from q1_core.contract import ACTOR_SHAPES, DT

CRITIC_SHAPES = dict(critic=(12,), feet=(2, 9), remaining=(1,), delta=(3,),
                     terrain=(1, 40, 30), wide=(1, 32, 32), hazard=(27, 20), fmn=(45,))


class Route(CommandTerm):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        from .state import Batch
        self.batch = Batch(env)

    @property
    def command(self):
        return self.batch.policy["command"]

    def _resample_command(self, env_ids):
        # The placement event has already selected the corresponding lane.
        self.batch.new_commands(env_ids)

    def _update_metrics(self):
        pass

    def _update_command(self):
        self.batch.snapshot()


@configclass
class RouteCfg(CommandTermCfg):
    class_type: type = Route
    resampling_time_range = (1.e6, 1.e6)


def state(env):
    return env.command_manager.get_term("route").batch


class Position(ActionTerm):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.batch = state(env)
        self._raw = torch.zeros((env.num_envs, 22), device=env.device)
        self.target = self._asset.data.default_joint_pos.torch.clone()

    @property
    def raw_actions(self):
        return self._raw

    @property
    def processed_actions(self):
        return self.target

    @property
    def action_dim(self):
        return 22

    def process_actions(self, actions):
        self._raw.copy_(actions)
        self.target = self.batch.begin(actions.clamp(-1., 1.))

    def apply_actions(self):
        self._asset.actuators.target_command.set_position_index(value=self.target)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self._raw[ids] = 0
        self.target[ids] = self.batch.home


@configclass
class PositionCfg(ActionTermCfg):
    class_type: type = Position
    asset_name: str = "robot"


def place(env, env_ids):
    state(env).reset(env_ids)


def difficulty(env, env_ids):
    return state(env).curriculum(env_ids)


def observe(env, group, key):
    batch = state(env)
    batch.snapshot()
    return getattr(batch, group)[key].clone()


def failure(env):
    batch = state(env)
    batch.snapshot()
    return batch.failed.clone()


def success(env):
    return state(env).success.clone()


def timeout(env):
    batch = state(env)
    return (env.episode_length_buf >= env.max_episode_length) & ~(batch.success | batch.failed)


def stability(env):
    return env.extras["reward_channels"][:, 0] / DT


def navigation(env):
    return env.extras["reward_channels"][:, 1] / DT
