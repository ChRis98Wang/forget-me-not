"""Exercise every self-occlusion link without distributing manufacturer assets."""
import importlib.util
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import mujoco
import numpy as np
import torch

from . import depth

if importlib.util.find_spec("warp"):
    import warp as wp
    from .distill_mesh import _solid
    from .distill_robot_mesh import RobotMesh
else:
    RobotMesh = None


def _box(path, half):
    vertices, faces = _solid(0, np.asarray(half))
    with path.open("wb") as f:
        f.write(struct.pack("<80sI", b"synthetic", len(faces)))
        for tri in vertices[faces]:
            f.write(struct.pack("<12x9fH", *tri.ravel(), 0))


def _fixture(folder):
    # Give each link its own clearly visible region. The BASELINK shell in
    # front of the lens must never be used for self-occlusion.
    _box(folder / "baselink.STL", [.1, .3, .3])
    xml = ['<mujoco><compiler angle="radian"/><worldbody><body name="BASELINK">',
           '<freejoint/><geom size=".05" group="1"/>']
    for leg, y in zip(("FL", "FR", "RL", "RR"), (.39, .13, -.13, -.39)):
        for k, part in enumerate(("HIP_ROLL", "HIP_PITCH", "KNEE", "FOOT")):
            name = f"{leg}_{part}_Link"
            _box(folder / (name + ".STL"), (.031, .024, .034))
            pos = f".67 {y} .27" if k == 0 else "0 0 -.18"
            xml.append(f'<body name="{name}" pos="{pos}" euler=".04 0 -.02">')
            if part != "FOOT" or leg.startswith("R"):
                axis = "1 0 0" if k == 0 else "0 1 0"
                xml.append(f'<joint axis="{axis}" ref=".035" pos="0 .01 -.01"/>')
            xml.append(f'<geom name="{name}" type="box" size=".031 .024 .034"/>')
        xml.append("</body>" * 4)
    return mujoco.MjModel.from_xml_string("".join(xml) + "</body></worldbody></mujoco>")


def _frame(b, device="cpu"):
    z = torch.full((b, depth.V25_HEIGHT, depth.V25_WIDTH), depth.FAR, device=device)
    return z, z.new_zeros((b, 3, *z.shape[1:])), torch.zeros_like(z)


@unittest.skipIf(RobotMesh is None, "optional Warp runtime missing")
class RobotMeshTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.model = _fixture(self.folder)

    def compare(self, device, stream):
        robot = RobotMesh(self.model, self.folder, device)
        self.assertEqual(len(robot.meshes), 16)
        self.assertEqual(robot.triangle_count, 16 * 12)
        q = torch.stack((torch.zeros(14), torch.linspace(-.12, .18, 14))).to(device)
        offset = torch.tensor([[0., 0., 0.], [.02, -.04, .01]], device=device)
        optical = torch.tensor(depth.rotation(np, [0., 7.], [0., 6.], [0., -4.]),
                               dtype=torch.float32, device=device)
        z, normals, rho = _frame(2, device)
        robot.render(q, offset, optical, z, normals, rho, stream)
        data = mujoco.MjData(self.model)
        for b in range(2):
            data.qpos[7:] = q[b].cpu().numpy()
            mujoco.mj_forward(self.model, data)
            target, normal, ids = depth.render(
                self.model, data, camera="tof_v25", raw=True, pitch_deg=0., mount=np.zeros(3),
                pose=(offset[b].cpu().numpy(), optical[b].cpu().numpy()),
                reflectance=np.arange(self.model.ngeom) + 1)
            actual = z[b].cpu().numpy()
            self.assertLessEqual(np.count_nonzero((actual < depth.FAR) ^ (target < depth.FAR)), 2)
            for name, count in robot.triangle_counts.items():
                self.assertEqual(count, 12)
                region = ids == self.model.geom(name).id + 1
                self.assertGreater(int(region.sum()), 35, name)
                same = region & (actual < depth.FAR)
                np.testing.assert_allclose(actual[same], target[same], atol=2.e-5, err_msg=name)
                np.testing.assert_allclose(normals[b].cpu().numpy()[:, same], normal[:, same], atol=2.e-5, err_msg=name)
        torch.testing.assert_close(rho, .25 * (z < depth.FAR))

    def test_each_link_matches_mujoco(self):
        self.compare("cpu", None)

    @unittest.skipUnless(torch.cuda.is_available(), "Requires CUDA")
    def test_borrow_cuda_stream(self):
        wp.init()
        stream = torch.cuda.Stream(device="cuda:0")
        shared = wp.stream_from_torch(stream)
        with torch.cuda.stream(stream), wp.ScopedStream(shared), patch.object(wp, "stream_from_torch") as wrap:
            self.compare("cuda:0", shared)
            wrap.assert_not_called()
            self.assertIs(wp.get_stream("cuda:0"), shared)

    def test_near_robot_or_scene_blocks_instead_of_revealing_background(self):
        robot = RobotMesh(self.model, str(self.folder), "cpu")
        q = torch.zeros(4, 14)
        optical = torch.eye(3).expand(4, 3, 3)
        offset = torch.tensor([[.53, .39, .27], [0., .39, .27], [0., .39, .27], [0., .39, .27]])
        z, normals, rho = _frame(4)
        z[:] = torch.tensor([2., .1, .3, 2.])[:, None, None]
        normals[:, 1] = 1.
        rho.fill_(.55)
        robot.render(q, offset, optical, z, normals, rho, None)
        row, col = depth.V25_HEIGHT // 2, depth.V25_WIDTH // 2
        torch.testing.assert_close(z[:3, row, col], torch.tensor([depth.FAR, depth.FAR, .3]))
        torch.testing.assert_close(rho[:, row, col], torch.tensor([0., 0., .55, .25]))
        torch.testing.assert_close(normals[:2, :, row, col], torch.zeros(2, 3))
        torch.testing.assert_close(normals[2, :, row, col], torch.tensor([0., 1., 0.]))
        self.assertAlmostEqual(float(z[3, row, col]), .639, places=3)
        self.assertLess(float(normals[3, 2, row, col]), -.99)
        robot.render(q[:0], offset[:0], optical[:0], z[:0], normals[:0], rho[:0], None)
        with self.assertRaises(ValueError):
            robot.render(q[:, :12], offset, optical, z, normals, rho, None)

    def test_missing_and_malformed_link_fail_early(self):
        link = self.folder / "FL_HIP_ROLL_Link.STL"
        link.write_bytes(link.read_bytes()[:-1])
        with self.assertRaisesRegex(ValueError, "FL_HIP_ROLL"):
            RobotMesh(self.model, self.folder, "cpu")
        link.unlink()
        with self.assertRaises(FileNotFoundError):
            RobotMesh(self.model, self.folder, "cpu")
