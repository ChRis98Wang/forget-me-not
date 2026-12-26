"""Course geometry checks. Set Q1_MODEL to include checks against the pinned robot."""
import os
import unittest
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from .contract import NOMINAL
from .course import Terrain, landing_fraction
from .prepare import FOOT_BODIES, FOOT_SPHERE_RADIUS, load_model
from .scenes import SCENE_NAMES, sample_scene


def _cases():
    for name in SCENE_NAMES:
        for level in range(5 if name == "platform" else 4):
            yield name, level


def _sample(name, level, seed=17):
    return sample_scene(name, np.random.default_rng(seed), level)


def _spawn(model, data, x, y, terrain, foot_ids):
    data.qpos[:2] = (x, y)
    normal = terrain.normal(x, y)
    mj.mju_quatZ2Vec(data.qpos[3:7], normal)
    data.qpos[7:] = NOMINAL
    mj.mj_forward(model, data)
    positions = data.geom_xpos[foot_ids]
    distance = (positions[:, 2] - terrain.height(*positions[:, :2].T)) * normal[2]
    data.qpos[2] += (FOOT_SPHERE_RADIUS - distance.min() - .0002) / normal[2]
    mj.mj_forward(model, data)


class SceneTests(unittest.TestCase):
    def test_same_seed_and_flat_standing_areas(self):
        for name, level in _cases():
            with self.subTest(name=name, level=level):
                terrain = _sample(name, level)
                same = _sample(name, level)
                self.assertIsInstance(terrain, Terrain)
                np.testing.assert_array_equal(terrain.boxes, same.boxes)
                np.testing.assert_array_equal(terrain.waypoints, same.waypoints)
                self.assertEqual(terrain.boxes.shape[1], 5)
                np.testing.assert_array_equal(terrain.waypoints[-1], terrain.goal)
                self.assertTrue((np.diff(terrain.waypoints[:, 0]) > 0).all())
                for goal, height in (((0., 0.), terrain.spawn_z), (terrain.goal, terrain.end_z)):
                    dx = np.linspace(-.29, .29, 5)[:, None]
                    dy = np.linspace(-.22, .22, 5)[None, :]
                    actual = terrain.height(goal[0] + dx, goal[1] + dy)
                    np.testing.assert_array_equal(actual, np.full((5, 5), height))

    def test_platform_and_pit_levels(self):
        self.assertEqual(len(SCENE_NAMES), 17)
        for level, expected in enumerate((.10, .20, .30, .40, .50)):
            terrain = _sample("platform", level)
            x0, x1, y0, y1, z = terrain.boxes[0]
            self.assertEqual(len(terrain.boxes), 1)
            self.assertAlmostEqual(x1 - x0, 1.10)
            self.assertAlmostEqual(y1 - y0, 1.10)
            self.assertEqual(z, expected)
            self.assertEqual(terrain.end_z, expected)
            np.testing.assert_allclose(terrain.goal, [(x0 + x1) / 2, (y0 + y1) / 2], atol=1e-15, rtol=0.)
            self.assertGreater(terrain.exit_goal[0] - x1, .60)
            self.assertEqual(terrain.height(*terrain.exit_goal), 0.)
        for name, level in _cases():
            terrain = _sample(name, level)
            if name in ("gaps", "stones"):
                gap_x = (terrain.boxes[0, 1] + terrain.boxes[1, 0]) / 2
                self.assertEqual(terrain.height(gap_x, 0.), -.45)
                self.assertGreater(terrain.boxes[:, 4].min(), -.04)
            else:
                self.assertEqual(terrain.floor, 0.)
            if name != "platform":
                self.assertIsNone(terrain.exit_goal)
        with self.assertRaises(ValueError):
            _sample("flat", 4)
        with self.assertRaises(ValueError):
            _sample("platform", -1)
        with self.assertRaises(ValueError):
            _sample("door", 0)

    def test_navigation_waypoints_clear_barriers(self):
        bare = b'<mujoco><worldbody><geom name="floor" type="plane" size="0 0 .01"/></worldbody></mujoco>'
        for name in ("corridor", "furniture", "clutter", "mixed"):
            for level in range(4):
                for seed in range(16):
                    terrain = _sample(name, level, seed)
                    route = np.vstack(([0., 0.], terrain.waypoints))
                    blend = np.linspace(0., 1., 121)[:, None]
                    course = np.concatenate([a + blend * (b - a) for a, b in zip(route[:-1], route[1:])])
                    world = ET.fromstring(terrain.xml(bare)).find("worldbody")
                    blockers = []
                    for geom in world.findall("geom"):
                        if not geom.attrib["name"].startswith("barrier_"):
                            continue
                        center = np.fromstring(geom.attrib["pos"], sep=" ")[:2]
                        size = np.fromstring(geom.attrib["size"], sep=" ")[:2]
                        radius = np.linalg.norm(np.maximum(0., np.abs(course - center) - size), axis=1)
                        clearance = .285 if name == "clutter" else .25
                        self.assertGreater(radius.min(), clearance, (name, level, seed, geom.attrib["name"]))
                        if size[1] - abs(center[1]) >= .08:
                            blockers.append(center)
                    if name == "clutter":
                        self.assertEqual(len(blockers), max(0, level - 1))
                        if len(blockers) == 2:
                            self.assertLess(blockers[0][1] * blockers[1][1], 0.)

    def test_slope_coverage_uses_the_landing_plane(self):
        terrain = _sample("ramp", 3)
        lo, hi = terrain.boxes[0, :2]
        x = lo + .18 * (hi-lo)
        q, rotation = np.empty(4), np.empty(9)
        mj.mju_quatZ2Vec(q, terrain.normal(x, 0.))
        mj.mju_quat2Mat(rotation, q)
        info = dict(landing_world=np.array([[x, 0., terrain.height(x, 0.)]]),
                    landing_rotation=rotation.reshape(1, 3, 3))
        self.assertAlmostEqual(landing_fraction(terrain, info, 0), 1.)
        info["landing_rotation"][0] = np.eye(3)
        self.assertLess(landing_fraction(terrain, info, 0), .6)

    def test_paired_difficulty_dimensions(self):
        def peak(terrain):
            return terrain.boxes[:, 4].max()

        def count(terrain):
            return len(terrain.boxes)

        def gap_width(terrain):
            return terrain.boxes[1:, 0] - terrain.boxes[:-1, 1]

        metrics = {
            "flat": (lambda t: t.goal[0],),
            "threshold": (peak,),
            "hurdles": (peak, count),
            "low_steps": (peak,),
            "corridor": (lambda t: t.boxes[1, 3] - t.boxes[0, 2],),
            "furniture": (peak, count),
            "clutter": (peak, count),
            "ramp": (peak,),
            "cross_slope": (peak,),
            "rough": (peak,),
            "rubble": (peak, count),
            "stairs_up": (peak, count),
            "stairs_down": (peak, count),
            "stones": (lambda t: gap_width(t).max(), lambda t: (t.boxes[:, 2] - t.boxes[:, 3]).max()),
            "gaps": (lambda t: gap_width(t).max(), count),
            "mixed": (peak, lambda t: t.boxes[-1, 4]),
            "platform": (peak,),
        }
        self.assertEqual(set(metrics), set(SCENE_NAMES))
        for name, measures in metrics.items():
            for seed in range(8):
                samples = [_sample(name, level, seed) for level in range(5 if name == "platform" else 4)]
                values = [[measure(terrain) for measure in measures] for terrain in samples]
                changes = np.diff(values, axis=0)
                self.assertTrue((changes >= 0.).all(), (name, seed, values))
                self.assertTrue((changes > 0.).any(axis=1).all(), (name, seed, values))


@unittest.skipUnless(os.environ.get("Q1_MODEL"), "set Q1_MODEL to a pinned Q1 V3 XML")
class ScenePhysicsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = load_model(os.environ["Q1_MODEL"])

    def _model(self, terrain):
        model = mj.MjModel.from_xml_string(terrain.xml(self.source))
        data = mj.MjData(model)
        feet = [model.geom(f"{body}_foot_{i}").id for body in FOOT_BODIES for i in range(5)]
        return model, data, feet

    def test_dense_clutter_blocks_straight_motion(self):
        for level in (2, 3):
            terrain = _sample("clutter", level)
            model, data, feet = self._model(terrain)
            _spawn(model, data, 0., 0., terrain, feet)
            routes = (
                (np.array([[0., 0.], terrain.goal]), level - 1),
                (np.vstack(([0., 0.], terrain.waypoints)), 0),
            )
            for route, expected in routes:
                barriers = set()
                for a, b in zip(route[:-1], route[1:]):
                    for blend in np.linspace(0., 1., 100):
                        data.qpos[:2] = a + blend * (b - a)
                        mj.mj_forward(model, data)
                        for contact in data.contact:
                            for geom in contact.geom:
                                name = model.geom(int(geom)).name
                                if name.startswith("barrier_"):
                                    barriers.add(name)
                self.assertEqual(len(barriers), expected, (level, expected, barriers))

    def test_spawn_and_raycast_height_agreement(self):
        rng = np.random.default_rng(521)
        group = np.array([1, 0, 0, 0, 0, 0], np.uint8)
        direction = np.array([0., 0., -1.])
        for name, level in _cases():
            with self.subTest(name=name, level=level):
                terrain = _sample(name, level)
                model, data, feet = self._model(terrain)
                _spawn(model, data, 0., 0., terrain, feet)
                contacts = [c for c in data.contact if (model.geom_bodyid[c.geom] == 0).any()]
                self.assertTrue(contacts)
                self.assertTrue(all(any(g in feet for g in c.geom) for c in contacts))
                if name == "platform":
                    geom = model.geom("platform")
                    self.assertEqual(geom.type.item(), mj.mjtGeom.mjGEOM_BOX)
                    np.testing.assert_array_equal(geom.quat, [1., 0., 0., 0.])
                model.geom_group[model.geom_bodyid != 0] = 1
                x = rng.uniform(-.70, terrain.goal[0] + 1., 160)
                y = rng.uniform(-.98, .98, 160)
                hit_positions, normals = [], []
                for xi, yi in zip(x, y):
                    geom_id = np.empty(1, np.int32)
                    normal = np.empty(3)
                    distance = mj.mj_ray(model, data, np.array([xi, yi, 2.]), direction,
                                         group, True, -1, geom_id, normal)
                    hit_positions.append(2. - distance)
                    normals.append(normal)
                    self.assertGreaterEqual(geom_id[0], 0)
                np.testing.assert_allclose(hit_positions, terrain.height(x, y), atol=2e-7, rtol=0.)
                np.testing.assert_allclose(normals, terrain.normal(x, y), atol=2e-6, rtol=0.)

    def test_sloped_geoms_take_contacts_and_batch_rays(self):
        for name in ("ramp", "cross_slope", "rough", "mixed"):
            terrain = _sample(name, 3)
            model, data, feet = self._model(terrain)
            x0, x1, y0, y1, _ = terrain.boxes[-1]
            spawn_x = x0 + (x1 - x0) * (.50 if name == "cross_slope" else .18)
            _spawn(model, data, spawn_x, 0., terrain, feet)
            contact_names = {model.geom(int(g)).name for c in data.contact for g in c.geom if c.efc_address >= 0}
            slope_geom = "step_ramp" if name == "mixed" else f"step_{name}"
            self.assertIn(slope_geom, contact_names)

            group = np.array([1, 0, 0, 0, 0, 0], np.uint8)
            model.geom_group[model.geom_bodyid != 0] = 1
            x = np.linspace(x0 + .2, x1 - .2, 8)
            y = np.linspace(y0 + .2, y1 - .2, 8)
            expected = np.column_stack((x, y, terrain.height(x, y)))
            source = np.array([(x0 + x1) / 2., 0., 3.])
            vectors = expected - source
            vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
            geom_ids = np.empty(len(vectors), np.int32)
            distances = np.empty(len(vectors))
            mj.mj_multiRay(model, data, source, vectors.ravel(), group, True, -1,
                           geom_ids, distances, None, len(vectors), 6.)
            np.testing.assert_array_equal(geom_ids, model.geom(slope_geom).id)
            np.testing.assert_allclose(source + vectors * distances[:, None], expected, atol=2e-7, rtol=0.)


if __name__ == "__main__":
    unittest.main()
