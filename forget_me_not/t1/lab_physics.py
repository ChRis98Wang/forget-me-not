"""T1 on Isaac Lab 3.1's kitless Newton MJWarp solver.

Use the public solver layer directly for the custom asynchronous recurrent
rollout. Newton owns dynamics. Its underlying MJWarp buffers expose the
exact substep contacts and per-world parameters used by the existing task.
"""
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import mujoco
import mujoco_warp as mjw
from mujoco_warp._src import collision_convex
import newton
import numpy as np
import torch
import warp as wp
from isaaclab_newton.physics.mjwarp_solver import MJWarpSolver
from isaaclab_newton.physics.mjwarp_solver_cfg import MJWarpSolverCfg
from isaaclab_newton.physics.newton_backend import capture_graph

from . import challenges, domain, gait, lab_substeps, lab_task
from .env import _PIT
from .lab_faults import OverflowPolicy, epa_workspace

SUBSTEPS = 10


@wp.kernel(enable_backward=False)
def _contacts(n: wp.array(dtype=int), world: wp.array(dtype=int),
              geom: wp.array(dtype=wp.vec2i), dist: wp.array(dtype=float),
              force: wp.array(dtype=wp.spatial_vector), body: wp.array(dtype=int),
              foot: wp.array(dtype=int), tiles: wp.array(dtype=int), floor: int,
              toys: bool, loads: wp.array2d(dtype=float), pit: wp.array(dtype=int),
              peaks: wp.array2d(dtype=float), precision: bool,
              owners: wp.array2d(dtype=int), part_peaks: wp.array2d(dtype=float)):
    i = wp.tid()
    if i >= n[0]:
        return
    a, b = geom[i][0], geom[i][1]
    if a < 0 or b < 0 or (body[a] == 0) == (body[b] == 0):
        return
    w = world[i]
    surface, limb, sign = a, b, float(1.)
    if body[a] != 0:
        surface, limb, sign = b, a, float(-1.)
    if surface == floor and dist[i] <= 0.:
        wp.atomic_max(pit, w, 1)
    if foot[limb] >= 0 and (not toys or surface == floor):
        wp.atomic_add(loads, w, foot[limb], sign * force[i][2])
    if toys and tiles[surface] >= 0:
        # The event filter works per physical toy, including compound pieces.
        tile = tiles[surface]
        magnitude = wp.length(wp.spatial_top(force[i]))
        if precision:
            owner = owners[w, tile]
            if 0 <= owner and owner < peaks.shape[1]:
                tile = owner
            # This buffer spans all 10 substeps. A shin/torso collision
            # invalidates a clean segment without masquerading as a footfall.
            part = foot[limb]
            if part < 0:
                part = 4
            wp.atomic_max(part_peaks, w, part, magnitude)
        wp.atomic_max(peaks, w, tile, magnitude)


def _mat(q):
    # MJWarp 4 stores scalar-first xquat, unlike Newton's scalar-last joint_q.
    w, x, y, z = q.unbind(-1)
    return torch.stack((1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y),
                        2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x),
                        2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)), -1).unflatten(-1, (3, 3))


def _build(m, count, device):
    if version("isaaclab") != "3.1.0" or version("newton") != "1.9.0":
        raise ValueError("Use the pinned Isaac Lab 3.1.0 / Newton 1.9.0 environment")
    # Save a canonical MJCF with the same actuator and terrain definitions.
    # Do not merge fixed foot links or convert position controls to force inputs.
    def builder():
        b = newton.ModelBuilder()
        newton.solvers.SolverMuJoCo.register_custom_attributes(b)
        return b
    one = builder()
    with TemporaryDirectory() as directory:
        source = str(Path(directory) / "t1.xml")
        mujoco.mj_saveLastXML(source, m)
        one.add_mjcf(source, ctrl_direct=True, parse_visuals=False, collapse_fixed_joints=False)
    batch = builder()
    batch.replicate(one, count)
    model = batch.finalize(device=str(device))
    cfg = MJWarpSolverCfg(nconmax=96, njmax=640, use_mujoco_contacts=True,
                          integrator="implicitfast", iterations=4, ls_iterations=4,
                          cone="elliptic", impratio=10.)
    solver = MJWarpSolver(cfg, model, wp.DeterministicMode.NOT_GUARANTEED)
    q = solver.native.mj_model
    order = solver.native.mjc_actuator_to_newton_idx.numpy()
    if (q.nq != m.nq or q.nv != m.nv or q.nbody != m.nbody or q.nsite != m.nsite
            or not np.array_equal(order, np.arange(12))
            or not np.array_equal(q.actuator_trnid, m.actuator_trnid)
            or not np.array_equal(q.jnt_dofadr, m.jnt_dofadr)
            or not np.allclose(q.body_mass, m.body_mass, atol=1e-5)
            or not np.allclose(q.actuator_forcerange, m.actuator_forcerange)
            or not np.allclose(q.actuator_gainprm, m.actuator_gainprm)
            or not np.allclose(q.actuator_biasprm, m.actuator_biasprm)):
        raise RuntimeError("Newton import changed T1 inertia, joint order or position servos")
    for i in range(m.nsite):
        if q.site(i).name.split("/")[-1].rsplit("_", 1)[0] != m.site(i).name:
            raise RuntimeError("Unexpected Newton site order")
    return model, solver


class Physics:
    def __init__(self, m, count, device, challenge, dr, graph, *, precision_walk=False):
        domain.validate(m)
        self.count, self.device = count, device
        self.model, self.solver = _build(m, count, device)
        self.state, self.ctrl = self.model.state(), self.model.control()
        self.base = self.solver.native.mj_model
        self.wm, self.d = self.solver.native.mjw_model, self.solver.native.mjw_data
        self.graph, self.capture, self.warm = None, graph and device.type == 'cuda', False
        # A reached iteration budget is not a contact-buffer overflow.
        self.overflow = OverflowPolicy(mjw.OverflowType)
        self.wm.opt.warn_overflow &= ~self.overflow.limits
        self.challenge = challenge
        self.toys = challenge == "toys"
        self.precision_walk = precision_walk
        if precision_walk and not self.toys:
            raise ValueError("Precision walking requires the toy terrain")
        self.constants = domain.WarpConstants(self.base, count) if dr else None
        self.home = torch.as_tensor(m.key("home").qpos.copy(), device=device, dtype=torch.float32)
        self.rest = torch.cat((self.home[:3], self.home[4:7], self.home[3:4], self.home[7:]))
        self.q = wp.to_torch(self.state.joint_q).view(count, m.nq)
        self.qd = wp.to_torch(self.state.joint_qd).view(count, m.nv)
        self.forces = wp.to_torch(self.state.body_f).view(count, m.nbody-1, 6)
        self.target = wp.to_torch(self.ctrl.mujoco.ctrl).view(count, 12)
        self.qpos, self.qvel = wp.to_torch(self.d.qpos), wp.to_torch(self.d.qvel)
        self.warmstart = wp.to_torch(self.d.qacc_warmstart)
        self.qacc = wp.to_torch(self.d.qacc)
        self.table = {self.base.geom(i).name.split("/")[-1].rsplit("_", 1)[0]: i
                      for i in range(self.base.ngeom)}
        self.floor = self.table["floor"]
        if precision_walk and self.base.geom_type[self.floor] != mujoco.mjtGeom.mjGEOM_PLANE:
            raise RuntimeError("Continuous walking requires an infinite ground plane")
        k = sum(key.startswith("tile_") for key in self.table)
        indexes = [self.table[f"tile_{i}"] for i in range(k)]
        self.tiles = torch.tensor(indexes, device=device, dtype=torch.long)
        feet = np.full(self.base.ngeom, -1, dtype=np.int32)
        for i, leg in enumerate(gait.LEGS):
            feet[self.table["foot_"+leg]] = i
        targets = np.full_like(feet, -1)
        targets[indexes] = np.arange(k)
        self.feet = wp.array(feet, dtype=int)
        self.toy_ids = wp.array(targets, dtype=int)
        self.contact_ids = wp.array(np.arange(self.d.naconmax, dtype=np.int32), dtype=int)
        self.impacts = wp.zeros(self.d.naconmax, dtype=wp.spatial_vector)
        self.loads = wp.zeros((count, 4), dtype=float)
        self.pit = wp.zeros(count, dtype=int)
        self.peaks = wp.zeros((count, k if self.toys else 1), dtype=float)
        # Stable addresses are required for all captured graph arguments.
        self.owners = wp.zeros((count, k) if precision_walk else (1, 1), dtype=int)
        self.part_peaks = wp.zeros((count, 5) if precision_walk else (1, 1), dtype=float)
        self.clock = torch.arange(SUBSTEPS, device=device, dtype=torch.int32)
        self.guard = lab_substeps.Guard(self.qpos, self.qvel, self.qacc, self.rest,
                                        self.q, self.qd, self.warmstart)
        if self.toys:
            self.peak_view = wp.to_torch(self.peaks)
            self.history = torch.empty(SUBSTEPS, count, k, device=device, dtype=torch.float32)

    def _field(self, name):
        v = wp.to_torch(getattr(self.wm, name))
        if v.shape[0] != self.count:
            raise RuntimeError(f"Newton did not expand {name} per world")
        return v

    def update_layout(self, ids, state):
        """Relocate terrain slots for selected worlds without resetting the robot.

        The fixed-size buffers are shared with the captured MJWarp step. Keep
        both the model and the cached world transforms of static geoms current.
        Terrain streaming leaves joint state, warm starts and time untouched.
        """
        if not len(ids):
            return
        pos, half = lab_task.terrain_boxes(state["layout"][ids], state["stones"][ids], self.challenge)
        ij = ids[:, None], self.tiles[None, :]
        self._field("geom_pos")[ij] = pos
        wp.to_torch(self.d.geom_xpos)[ij] = pos
        self._field("geom_size")[ij] = half
        self._field("geom_aabb")[ij[0], ij[1], 1] = half
        self._field("geom_rbound")[ij] = half.norm(dim=-1)
        if self.precision_walk:
            wp.to_torch(self.owners)[ids] = state["toy_object"][ids]

    def reset(self, mask, ids, state, starts, velocity, params):
        fields = {}
        if self.constants is not None:
            fields = domain.model_fields(np, self.base, {k: x[mask] for k, x in params.items()})
            derived = self.constants.reset(mask, params)
            fields.update({k: v[mask] for k, v in derived.items()})
        # One upload shared by the per-world model fields and reset state.
        # The CPU already selected only the worlds whose episode ended.
        values = lab_substeps.upload_fields(dict(fields, starts=starts, velocity=velocity), self.device)
        q, qd = values.pop("starts"), values.pop("velocity")
        for name, x in values.items():
            self._field(name)[ids] = x
        if self.constants is not None:
            wp.to_torch(self.model.body_com).view(self.count, -1, 3)[ids] = values["body_ipos"][:, 1:]

        self.update_layout(ids, state)
        floor = torch.where(state["stones"][ids], _PIT, 0.)
        for x in (self._field("geom_pos"), wp.to_torch(self.d.geom_xpos)):
            x[ids, self.floor, 2] = floor
        # The last Newton mask entry selects unreplicated global bodies.
        worlds = torch.from_numpy(np.append(mask, False)).to(self.device, non_blocking=True)
        self.solver.reset(self.state, wp.from_torch(worlds))
        self.qpos[ids], self.qvel[ids] = q, qd
        self.q[ids] = torch.cat((q[:, :3], q[:, 4:7], q[:, 3:4], q[:, 7:]), 1)
        self.qd[ids] = qd
        self.forces[ids] = 0.
        self.warmstart[ids] = 0.
        wp.to_torch(self.d.time)[ids] = 0.
        newton.eval_fk(self.model, self.state.joint_q, self.state.joint_qd, self.state)
        return self.read()

    def read(self):
        # The reward and proprioception both refer to the end of integration.
        mjw.kinematics(self.wm, self.d)
        return SimpleNamespace(qpos=self.qpos, qvel=self.qvel,
                               xmat=_mat(wp.to_torch(self.d.xquat)),
                               site_xpos=wp.to_torch(self.d.site_xpos))

    def _solve(self):
        with epa_workspace(collision_convex):
            self.solver.step(self.state, self.state, self.ctrl, None, .002)
        d = self.d
        mjw.contact_force(self.wm, d, self.contact_ids, True, self.impacts)
        wp.launch(_contacts, dim=d.naconmax, inputs=[
            d.nacon, d.contact.worldid, d.contact.geom, d.contact.dist, self.impacts,
            self.wm.geom_bodyid, self.feet, self.toy_ids, self.floor, self.toys,
            self.loads, self.pit, self.peaks, self.precision_walk, self.owners, self.part_peaks])

    def advance(self, command, state, params):
        self.loads.zero_()
        self.pit.zero_()
        if self.precision_walk:
            self.part_peaks.zero_()
        failed = torch.zeros(self.count, dtype=torch.bool, device=self.device)
        # Newton clears d.overflow on each 2 ms step, including graph replays.
        overflow = torch.empty((SUBSTEPS, self.count), dtype=torch.int32, device=self.device)
        self.guard.tick(overflow, failed)
        if params is None:
            self.target.copy_(command)
        else:
            issued, force = lab_substeps.controls(self.clock, params, state["steps"],
                                                   state["last_ctrl"], command)
        for i in range(SUBSTEPS):
            if params is not None:
                self.target.copy_(issued[i])
                self.forces[:, 0].copy_(force[i])
            if self.toys:
                self.peaks.zero_()
            if not self.warm or not self.capture:
                self._solve()
                self.warm = True
            else:
                if self.graph is None:
                    # Capture only stable buffers, after the JIT warmup. All
                    # solver inputs including DR are updated in place thereafter.
                    self.graph = capture_graph(str(self.device), self._solve)
                wp.capture_launch(self.graph)
            overflow[i].copy_(wp.to_torch(self.d.overflow))
            self.guard.check(i, self.overflow.local)
            if self.toys:
                self.history[i].copy_(self.peak_view)
        if self.toys:
            state["cooldown"], state["events"], state["peak"] = lab_substeps.toy_contacts(
                self.clock, self.history, state["cooldown"])
        if self.precision_walk:
            hit = wp.to_torch(self.part_peaks) > challenges.TOY_THRESHOLD
            state["toy_touch"], state["toy_body_touch"] = hit[:, :4], hit[:, 4]
        state["last_ctrl"] = command
        loads = wp.to_torch(self.loads)
        failed |= ~torch.isfinite(loads).all(1)
        if self.toys:
            failed |= ~torch.isfinite(state["peak"])
        return self.read(), loads > 2.*SUBSTEPS, wp.to_torch(self.pit).bool(), failed, overflow
