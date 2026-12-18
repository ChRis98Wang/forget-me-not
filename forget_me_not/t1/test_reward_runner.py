"""Adaptive speed follows the target task and persists across training restarts."""
import unittest

from . import runner


def configure(*flags, ckpt=None):
    args = runner.parser(True).parse_args(["--device", "cpu", *flags])
    return runner.configure(args, ckpt or {}, True)


class AdaptiveSpeedRunnerTests(unittest.TestCase):
    def test_supported_tasks_and_old_checkpoints(self):
        for terrain in ("bridge", "toys"):
            for mode in ("--waypoint", "--stair-velocity"):
                with self.subTest(mode=mode, terrain=terrain):
                    _, target, env, course = configure(mode, "--challenge", terrain, "--start-level", "7")
                    self.assertTrue(env.pop("adaptive_speed"))
                    self.assertEqual(env["speed"], .20)
                    self.assertEqual(target, 50000 if mode == "--stair-velocity" else 10000)
                    old = dict(profile="paper", iteration=120, env=env, curriculum=course.state())
                    start, end, restored, resumed_course = configure("--until", "50000", ckpt=old)
                    self.assertTrue(restored["adaptive_speed"])
                    self.assertEqual((start, end, resumed_course), (120, 50000, course))
                    self.assertNotIn("adaptive_speed", old["env"])

    def test_resume_respects_both_saved_values_and_explicit_overrides(self):
        for enabled, flag in ((True, "--no-adaptive-speed"), (False, "--adaptive-speed")):
            with self.subTest(enabled=enabled):
                _, _, env, course = configure("--challenge", "bridge", "--stair-velocity", "--speed", ".17")
                env["adaptive_speed"] = enabled
                saved = dict(env=env, curriculum=course.state())
                self.assertIs(configure(ckpt=saved)[2]["adaptive_speed"], enabled)
                changed = configure(flag, ckpt=saved)[2]
                self.assertIs(changed["adaptive_speed"], not enabled)
                self.assertEqual(changed["speed"], .17)

    def test_transfer_resolves_target_terrain_instead_of_source(self):
        _, _, env, _ = configure("--waypoint", "--terrain", "toys", "--no-adaptive-speed")
        self.assertFalse(env["adaptive_speed"])
        source = dict(profile="small", env=env)
        flags = ("--init-from", "toy.pt")
        self.assertTrue(configure(*flags, "--terrain", "bridge", ckpt=source)[2]["adaptive_speed"])
        env["adaptive_speed"] = True
        self.assertNotIn("adaptive_speed", configure(*flags, ckpt=source)[2])
        new = configure(*flags, "--challenge", "bridge", "--no-adaptive-speed", ckpt=source)[2]
        self.assertFalse(new["adaptive_speed"])

    def test_unsupported_tasks_are_unchanged(self):
        for flags in ((), ("--waypoint", "--terrain", "stones"), ("--waypoint", "--terrain", "flat"),
                      ("--challenge", "bridge"), ("--challenge", "toys")):
            with self.subTest(flags=flags):
                self.assertNotIn("adaptive_speed", configure(*flags)[2])
                self.assertNotIn("adaptive_speed", configure(*flags, "--no-adaptive-speed")[2])
                with self.assertRaisesRegex(ValueError, "--adaptive-speed"):
                    configure(*flags, "--adaptive-speed")


class StairVelocityCapTests(unittest.TestCase):
    direct = ("--challenge", "bridge", "--stair-velocity")

    @staticmethod
    def caps(*flags, ckpt=None):
        env = configure(*flags, ckpt=ckpt)[2]
        return env["forward_cap"], env["reverse_cap"]

    def test_default_old_resume_and_inclusive_limits(self):
        _, _, env, course = configure(*self.direct)
        self.assertEqual((env.pop("forward_cap"), env.pop("reverse_cap")), (.40, .30))
        old = dict(env=env, curriculum=course.state())
        self.assertEqual(self.caps(ckpt=old), (.40, .30))
        self.assertEqual(self.caps(*self.direct, "--forward-cap", ".50", "--reverse-cap", ".10"), (.50, .10))
        self.assertEqual(self.caps(*self.direct, "--forward-cap", ".10", "--reverse-cap", ".50"), (.10, .50))

    def test_resume_inherits_each_cap_and_transfer_resets_both(self):
        _, _, env, course = configure(*self.direct, "--forward-cap", ".45", "--reverse-cap", ".34")
        saved = dict(profile="small", env=env, curriculum=course.state())
        self.assertEqual(self.caps(ckpt=saved), (.45, .34))
        self.assertEqual(self.caps("--forward-cap", ".50", ckpt=saved), (.50, .34))
        self.assertEqual(self.caps("--reverse-cap", ".50", ckpt=saved), (.45, .50))
        transfer = ("--init-from", "direct.pt", "--challenge", "toys")
        self.assertEqual(self.caps(*transfer, "--stair-velocity", ckpt=saved), (.40, .30))
        target = configure(*transfer, "--waypoint", ckpt=saved)[2]
        self.assertNotIn("forward_cap", target)
        self.assertNotIn("reverse_cap", target)

    def test_reject_bad_caps_and_unsupported_modes(self):
        for flag in ("--forward-cap", "--reverse-cap"):
            for value in (".099", ".501", "nan", "inf"):
                with self.subTest(flag=flag, value=value), self.assertRaisesRegex(ValueError, flag):
                    configure(*self.direct, flag, value)
            for flags in ((), ("--challenge", "bridge"), ("--challenge", "bridge", "--waypoint")):
                with self.subTest(flag=flag, flags=flags), self.assertRaisesRegex(ValueError, flag):
                    configure(*flags, flag, ".40")
