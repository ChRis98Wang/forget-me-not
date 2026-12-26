"""Q1 V3 sensor boundary and simulation."""
from .contract import (
    ACTION_SCALE, ACTOR_SHAPES, DT, FRAME_STRIDE, JOINTS, NOMINAL, SOLE_CENTER,
    SOLE_POINTS, Camera, action_target, gait_frequency, validate_actor,
)


def __getattr__(name):
    if name == "Q1Env":
        from .env import Q1Env
        return Q1Env
    raise AttributeError(name)
