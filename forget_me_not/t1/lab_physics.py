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

from . import challenges, domain, gait, lab_task
from .env import _PIT
from .lab_faults import OverflowPolicy, epa_workspace

SUBSTEPS = 10


@wp.kernel(enable_backward=False)
def _contacts(n: wp.array(dtype=int), world: wp.array(dtype=int),
              geom: wp.array(dtype=wp.vec2i), dist: wp.array(dtype=float),
              force: wp.array(dtype=wp.spatial_vector), body: wp.array(dtype=int),
              foot: wp.array(dtype=int), tiles: wp.array(dtype=int), floor: int,
              toys: bool, loads: wp.array2d(dtype=float), pit: wp.array(dtype=int),
              peaks: wp.array2d(dtype=float)):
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
        # All robot links count. Sum contact events, not manifold points.
        wp.atomic_max(peaks, w, tiles[surface], wp.length(wp.spatial_top(force[i])))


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
    def __init__(self, m, count, device, challenge, dr, graph):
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

    def reset(self, mask, ids, state, starts, velocity, params):
        def upload(x):
            return torch.as_tensor(x, device=self.device, dtype=torch.float32)

        def field(name):
            v = wp.to_torch(getattr(self.wm, name))
            if v.shape[0] != self.count:
                raise RuntimeError(f"Newton did not expand {name} per world")
            return v

        if self.constants is not None:
            fields = domain.model_fields(np, self.base, {k: x[mask] for k, x in params.items()})
            derived = self.constants.reset(mask, params)
            fields.update({k: v[mask] for k, v in derived.items()})
            for name, x in fields.items():
                field(name)[ids] = upload(x)
            wp.to_torch(self.model.body_com).view(self.count, -1, 3)[ids] = upload(fields["body_ipos"][:, 1:])

        stones = state["stones"][ids]
        pos, half = lab_task.terrain_boxes(state["layout"][ids], stones, self.challenge)
        ij = ids[:, None], self.tiles[None, :]
        # World geoms are static in MJWarp. Update both the collision model and
        # cached world positions, including all inactive boxes and the pit.
        for x in (field("geom_pos"), wp.to_torch(self.d.geom_xpos)):
            x[ij] = pos
            x[ids, self.floor, 2] = torch.where(stones, _PIT, 0.)
        field("geom_size")[ij] = half
        field("geom_aabb")[ij[0], ij[1], 1] = half
        field("geom_rbound")[ij] = half.norm(dim=-1)
        # The last Newton mask entry selects unreplicated global bodies.
        worlds = torch.as_tensor(np.append(mask, False), device=self.device)
        self.solver.reset(self.state, wp.from_torch(worlds))
        q, qd = upload(starts[mask]), upload(velocity[mask])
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
            self.loads, self.pit, self.peaks])

    def advance(self, command, state, params):
        self.loads.zero_()
        self.pit.zero_()
        failed = torch.zeros(self.count, dtype=torch.bool, device=self.device)
        # Newton clears d.overflow on each 2 ms step, including graph replays.
        overflow = torch.empty((SUBSTEPS, self.count), dtype=torch.int32, device=self.device)
        if self.toys:
            state["peak"] = torch.zeros_like(state["peak"])
            state["events"] = torch.zeros_like(state["events"])
        if params is None:
            self.target.copy_(command)
        for i in range(SUBSTEPS):
            if params is not None:
                issued = torch.where((i < params["delay"])[:, None], state["last_ctrl"], command)
                self.target.copy_(issued)
                t = state["steps"] * SUBSTEPS + i - params["push_tick"]
                active = (t >= 0) & (t % domain.PUSH_PERIOD < domain.PUSH_DURATION)
                sign = torch.where((t // domain.PUSH_PERIOD) % 2 == 0, 1., -1.)
                force = params["wrench"] * (sign * active)[:, None]
                force[:, 2].abs_()
                self.forces[:, 0].copy_(force)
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
            bits = wp.to_torch(self.d.overflow)
            overflow[i].copy_(bits)
            failed |= (bits & self.overflow.local) != 0
            if self.toys:
                forces = wp.to_torch(self.peaks)
                active = forces > challenges.TOY_THRESHOLD
                cooldown = state["cooldown"]
                state["events"] += (active & (cooldown == 0)).sum(-1)
                state["cooldown"] = torch.where(active, SUBSTEPS, (cooldown-1).clamp_min(0))
                state["peak"] = torch.maximum(state["peak"], forces.amax(-1))
            failed |= (~torch.isfinite(self.qpos).all(1) | ~torch.isfinite(self.qacc).all(1)
                       | ~(self.qvel.abs() <= 1000.).all(1))
            self.q.copy_(torch.where(failed[:, None], self.rest, self.q))
            self.qd.masked_fill_(failed[:, None], 0.)
            self.warmstart.masked_fill_(failed[:, None], 0.)
        state["last_ctrl"] = command
        loads = wp.to_torch(self.loads)
        failed |= ~torch.isfinite(loads).all(1)
        if self.toys:
            failed |= ~torch.isfinite(state["peak"])
        return self.read(), loads > 2.*SUBSTEPS, wp.to_torch(self.pit).bool(), failed, overflow
