"""Task registry for the standalone Q1 MuJoCo CLI. No simulator imports."""
from dataclasses import dataclass

INPUT_VERSION = "q1-sensors-v1"
DEFAULT_TASK = {"fmn": "round_trip", "long": "legacy"}


@dataclass(frozen=True)
class TaskSpec:
    id: str
    title: str
    scene: str
    mode: str = "walk"
    max_level: int = 3

    @property
    def levels(self):
        return tuple(range(self.max_level + 1))

    @property
    def climbing(self):
        return self.mode in ("climb", "traverse")

    @property
    def classic(self):
        return self.scene == "classic"


def _walk(name, title):
    return TaskSpec(name, title, name)


_WALKS = [
    _walk("flat", "平地行走与站稳"),
    _walk("threshold", "跨门槛"),
    _walk("hurdles", "连续矮障碍"),
    _walk("low_steps", "低台阶"),
    _walk("corridor", "窄走廊通行"),
    _walk("furniture", "绕过家具与箱子"),
    _walk("clutter", "密集小障碍"),
    _walk("ramp", "纵向斜坡"),
    _walk("cross_slope", "横坡通行"),
    _walk("rough", "连续起伏地面"),
    _walk("rubble", "碎石路"),
    _walk("stairs_up", "上楼站稳"),
    _walk("stairs_down", "下楼站稳"),
    _walk("stones", "随机踏石通行"),
    _walk("gaps", "跨沟缝"),
    _walk("mixed", "混合地形"),
]
_CATALOG = {spec.id: spec for spec in (
    *_WALKS,
    TaskSpec("round_trip", "踏石往返与遮挡倒退", "classic", "round_trip"),
    TaskSpec("legacy", "原有四级单程导航", "classic"),
    TaskSpec("start_stop", "起步、途中停稳、再起步", "flat", "start_stop"),
    TaskSpec("velocity", "全向速度与转向跟踪", "flat", "velocity"),
    TaskSpec("climb", "上独立高台后站稳", "platform", "climb", 4),
    TaskSpec("climb_down", "上台站稳后从另一侧下台", "platform", "traverse", 4),
)}
_FMN = ("round_trip flat start_stop velocity threshold hurdles corridor furniture ramp "
        "cross_slope rough rubble stairs_up stairs_down climb climb_down")
_LONG = ("legacy flat velocity ramp cross_slope threshold low_steps stairs_up stairs_down "
         "corridor furniture clutter rough rubble stones gaps mixed")
TASKS = {family: {key: _CATALOG[key] for key in names.split()}
         for family, names in (("fmn", _FMN), ("long", _LONG))}


def task_spec(family, task_id=None):
    try:
        return TASKS[family][DEFAULT_TASK[family] if task_id is None else task_id]
    except KeyError as exc:
        raise ValueError(f"unknown Q1 task {family}/{task_id}") from exc
