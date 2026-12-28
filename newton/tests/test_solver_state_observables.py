# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""State observables: the mass matrix and generalized bias a solver publishes for the state it leaves behind.

After ``step()`` and ``forward()`` the requested ``mass_matrix`` and
``generalized_bias`` describe the state the call leaves behind. The references
are Newton's own evaluators on that state:

    M(q) = eval_mass_matrix(H=...)                      (CRBA, armature on the diagonal)
    b(q, q̇) = C(q, q̇) q̇ + g(q) = coriolis_force + gravity_force   (eval_inverse_dynamics_passive)

Every world holds a fixed-base revolute / prismatic arm with armature, PD
drives, passive damping, a constant ``joint_f`` and a ``body_f`` on its tip, and
a free box resting on the ground, so contacts are active. The published values
must exclude all of those forces and every solver-specific mass-matrix term.
"""

import unittest

import numpy as np
import warp as wp

import newton
from newton.solvers import SolverBase
from newton.tests.unittest_utils import (
    MUJOCO_MODULES,
    add_function_test,
    get_cuda_test_devices,
    get_test_devices,
    requires,
)

DT = 1.0 / 200.0
WORLD_COUNT = 4
ARM_LINKS = 4
FREE_BODY = ARM_LINKS  # world-local index of the free box
BOX_HALF = (0.08, 0.05, 0.04)

# published-vs-reference bounds of the plan: M per articulation relative to max|M|, b relative to max(1, max|b|)
MASS_MATRIX_RTOL = 1.0e-4
BIAS_RTOL = 1.0e-4


def _state_kinds(*names: str) -> frozenset[str]:
    """Return the state observable kinds, all of them when no attribute names are given."""
    kinds = SolverBase.ObservableKind
    names = names or ("MASS_MATRIX", "GENERALIZED_BIAS")
    return frozenset(getattr(kinds, name) for name in names)


def _build_model(device, *, free_body: bool = True) -> newton.Model:
    """Replicate a 4-DoF fixed-base arm and, optionally, a free box resting on the ground."""
    world = newton.ModelBuilder(up_axis=newton.Axis.Z)
    drive = {"target_ke": 40.0, "target_kd": 2.0, "damping": 0.05}

    # explicit inertias with offset COMs couple every DoF; the arm has no shapes, so it never collides
    links = [
        world.add_link(
            com=wp.vec3(0.05, 0.02, -0.1),
            mass=1.2,
            inertia=wp.mat33(0.02, 0.001, 0.0, 0.001, 0.015, 0.002, 0.0, 0.002, 0.01),
        ),
        world.add_link(com=wp.vec3(0.1, 0.0, 0.01), mass=0.8, inertia=wp.mat33(np.diag([0.004, 0.01, 0.01]))),
        world.add_link(
            com=wp.vec3(0.0, 0.03, -0.12),
            mass=0.6,
            inertia=wp.mat33(0.006, 0.0, 0.0005, 0.0, 0.006, 0.0, 0.0005, 0.0, 0.001),
        ),
        world.add_link(com=wp.vec3(0.02, 0.0, -0.06), mass=0.3, inertia=wp.mat33(np.diag([0.001, 0.0012, 0.0008]))),
    ]
    joints = [
        world.add_joint_revolute(
            -1,
            links[0],
            axis=newton.Axis.Y,
            parent_xform=wp.transform(wp.vec3(0.0, 0.0, 2.0), wp.quat_identity()),
            armature=0.05,
            **drive,
        ),
        world.add_joint_prismatic(
            links[0],
            links[1],
            axis=newton.Axis.X,
            parent_xform=wp.transform(wp.vec3(0.1, 0.0, -0.2), wp.quat_identity()),
            armature=0.1,
            **drive,
        ),
        world.add_joint_revolute(
            links[1],
            links[2],
            axis=newton.Axis.X,
            parent_xform=wp.transform(wp.vec3(0.2, 0.0, 0.0), wp.quat_identity()),
            armature=0.02,
            **drive,
        ),
        world.add_joint_revolute(
            links[2],
            links[3],
            axis=newton.Axis.Y,
            parent_xform=wp.transform(wp.vec3(0.0, 0.0, -0.25), wp.quat_identity()),
            armature=0.01,
            **drive,
        ),
    ]
    world.add_articulation(joints)

    if free_body:
        # 0.5 mm into the ground; the shape offset moves the COM away from the body origin
        hx, hy, hz = BOX_HALF
        box = world.add_body(
            xform=wp.transform(wp.vec3(1.0, 0.0, hz - 5.0e-4), wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), 0.3))
        )
        world.add_shape_box(box, xform=wp.transform(wp.vec3(0.02, -0.01, 0.0), wp.quat_identity()), hx=hx, hy=hy, hz=hz)

    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    builder.add_ground_plane()
    builder.replicate(world, WORLD_COUNT)
    return builder.finalize(device=device)


def _make_mujoco(model, *, deterministic: bool = False):
    """SolverMuJoCo (MuJoCo Warp, implicitfast) with its own contacts."""
    mode = wp.DeterministicMode.RUN_TO_RUN if deterministic else None
    return newton.solvers.SolverMuJoCo(model, integrator="implicitfast", deterministic=mode), None


def _make_steel(model, *, deterministic: bool = False):
    """SolverSteel with default options and a Newton collision pipeline."""
    mode = wp.DeterministicMode.RUN_TO_RUN if deterministic else None
    return newton.solvers.SolverSteel(model, deterministic=mode), newton.CollisionPipeline(model, deterministic=mode)


SOLVERS = {
    "mujoco": requires(*MUJOCO_MODULES)(_make_mujoco),
    "steel": _make_steel,
}


def _joint_world_mask(model, worlds) -> np.ndarray:
    """Select the joints of ``worlds``, or every joint when ``worlds`` is None."""
    joint_world = model.joint_world.numpy()
    return np.ones_like(joint_world, dtype=bool) if worlds is None else np.isin(joint_world, list(worlds))


def _write_random_joint_state(model, state, rng, *, worlds=None, lift_free_body: bool):
    """Write random joint coordinates and nonzero velocities into ``state`` without updating body poses.

    Arm joints get random positions and velocities. The free box either stays where it is with a small
    planar velocity and spin, so it keeps its ground contact, or is lifted to a random pose in the air
    with a random twist.
    """
    joint_q = state.joint_q.numpy()
    joint_qd = state.joint_qd.numpy()
    joint_type = model.joint_type.numpy()
    q_start = model.joint_q_start.numpy()
    qd_start = model.joint_qd_start.numpy()
    for j in np.flatnonzero(_joint_world_mask(model, worlds)):
        q, qd = q_start[j], qd_start[j]
        if joint_type[j] == newton.JointType.FREE:
            if lift_free_body:
                joint_q[q : q + 3] = (1.0 + rng.uniform(-0.1, 0.1), rng.uniform(-0.1, 0.1), rng.uniform(0.5, 0.8))
                quat = rng.normal(size=4)
                joint_q[q + 3 : q + 7] = quat / np.linalg.norm(quat)
                joint_qd[qd : qd + 3] = rng.uniform(-0.5, 0.5, 3)
                joint_qd[qd + 3 : qd + 6] = rng.uniform(-2.0, 2.0, 3)
            else:
                joint_qd[qd : qd + 6] = (rng.uniform(-0.2, 0.2), rng.uniform(-0.2, 0.2), 0.0, 0.0, 0.0, 1.0)
        else:
            joint_q[q : q_start[j + 1]] = rng.uniform(-0.8, 0.8, q_start[j + 1] - q)
            joint_qd[qd : qd_start[j + 1]] = rng.uniform(-1.5, 1.5, qd_start[j + 1] - qd)
    state.joint_q.assign(joint_q)
    state.joint_qd.assign(joint_qd)


class _Sim:
    """A model, its solver, contacts and double-buffered states, stepped like an application loop."""

    def __init__(self, device, make_solver, *, free_body: bool = True, deterministic: bool = False, seed: int = 0):
        self.model = _build_model(device, free_body=free_body)
        self.solver, self.pipeline = make_solver(self.model, deterministic=deterministic)
        self.contacts = None if self.pipeline is None else self.pipeline.contacts()

        # the same constant generalized and external forces in every simulation, independent of the state seed
        forces = np.random.default_rng(1234)
        self.control = self.model.control()
        joint_f = np.zeros(self.model.joint_dof_count, dtype=np.float32)
        arm_dofs = self.model.joint_qd_start.numpy()[: ARM_LINKS + 1]
        bodies_per_world = self.model.body_count // WORLD_COUNT
        for w in range(WORLD_COUNT):
            offset = w * (self.model.joint_dof_count // WORLD_COUNT)
            joint_f[offset + arm_dofs[0] : offset + arm_dofs[-1]] = forces.uniform(-0.3, 0.3, ARM_LINKS)
        self.control.joint_f.assign(joint_f)
        body_f = np.zeros((self.model.body_count, 6), dtype=np.float32)
        body_f[ARM_LINKS - 1 :: bodies_per_world] = (0.2, -0.1, 0.3, 0.02, 0.0, -0.01)

        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        for state in (self.state_0, self.state_1):
            state.body_f.assign(body_f)
        _write_random_joint_state(self.model, self.state_0, np.random.default_rng(seed), lift_free_body=False)
        newton.eval_fk(self.model, self.state_0.joint_q, self.state_0.joint_qd, self.state_0)

    def step_into(self, state_in, state_out, observables=None):
        """Detect contacts on ``state_in`` when the solver needs Newton contacts, then step into ``state_out``."""
        contacts = None
        if self.pipeline is not None:
            self.pipeline.collide(state_in, self.contacts)
            contacts = self.contacts
        self.solver.step(state_in, state_out, self.control, contacts, DT, observables=observables)

    def step(self, observables=None):
        """Step ``state_0`` into ``state_1`` and swap them, so ``state_0`` is the state the step left behind."""
        self.step_into(self.state_0, self.state_1, observables)
        self.state_0, self.state_1 = self.state_1, self.state_0


def _reference(model, state):
    """Return M, b and the FK body poses and twists of ``state``'s joint coordinates, evaluated on a copy."""
    scratch = model.state()
    scratch.joint_q.assign(state.joint_q)
    scratch.joint_qd.assign(state.joint_qd)
    newton.eval_fk(model, scratch.joint_q, scratch.joint_qd, scratch)

    dofs = model.max_dofs_per_articulation
    mass_matrix = wp.zeros((model.articulation_count, dofs, dofs), dtype=wp.float32, device=model.device)
    newton.eval_mass_matrix(model, scratch, H=mass_matrix)
    gravity = wp.zeros(model.joint_dof_count, dtype=wp.float32, device=model.device)
    coriolis = wp.zeros_like(gravity)
    newton.eval_inverse_dynamics_passive(model, scratch, gravity_force=gravity, coriolis_force=coriolis)
    return mass_matrix.numpy(), gravity.numpy() + coriolis.numpy(), scratch.body_q.numpy(), scratch.body_qd.numpy()


def _articulation_dofs(model):
    """Return the first flat DoF and the DoF count of every articulation."""
    joint_start = model.articulation_start.numpy()
    qd_start = model.joint_qd_start.numpy()
    first = qd_start[joint_start[:-1]]
    return first, qd_start[joint_start[1:]] - first


def assert_mass_matrix(test, model, published, expected, msg=""):
    """Check max|ΔM| <= 1e-4 max|M| per articulation and exactly zero padding."""
    _, counts = _articulation_dofs(model)
    for a, n in enumerate(counts):
        scale = np.abs(expected[a, :n, :n]).max()
        error = np.abs(published[a, :n, :n] - expected[a, :n, :n]).max()
        test.assertLessEqual(error, MASS_MATRIX_RTOL * scale, f"{msg}mass_matrix of articulation {a}")
        padding = published[a].copy()
        padding[:n, :n] = 0.0
        test.assertFalse(padding.any(), f"{msg}mass_matrix padding of articulation {a} is nonzero")


def assert_bias(test, model, published, expected, msg=""):
    """Check max|Δb| <= 1e-4 max(1, max|b|) per articulation."""
    for a, (first, n) in enumerate(zip(*_articulation_dofs(model), strict=True)):
        dofs = slice(first, first + n)
        scale = max(1.0, np.abs(expected[dofs]).max())
        error = np.abs(published[dofs] - expected[dofs]).max()
        test.assertLessEqual(error, BIAS_RTOL * scale, f"{msg}generalized_bias of articulation {a}")


def assert_state_observables(test, model, observables, state, msg=""):
    """Check every requested state observable against the reference evaluated on ``state``."""
    mass_matrix, bias, _, _ = _reference(model, state)
    kinds = SolverBase.ObservableKind
    if observables.is_requested(kinds.MASS_MATRIX):
        assert_mass_matrix(test, model, observables.mass_matrix.numpy(), mass_matrix, msg)
    if observables.is_requested(kinds.GENERALIZED_BIAS):
        assert_bias(test, model, observables.generalized_bias.numpy(), bias, msg)


def assert_body_state_matches_fk(test, model, state, msg="", *, bodies=None):
    """Check body_q against FK (<= 1e-6, rotations up to sign) and body_qd against FK (<= 1e-5).

    ``bodies`` optionally selects the checked bodies with a boolean mask of shape ``(body_count,)``.
    """
    _, _, body_q, body_qd = _reference(model, state)
    published, published_qd = state.body_q.numpy(), state.body_qd.numpy()
    if bodies is not None:
        body_q, body_qd, published, published_qd = (
            body_q[bodies],
            body_qd[bodies],
            published[bodies],
            published_qd[bodies],
        )
    # q and -q are the same rotation
    sign = np.where(np.sum(published[:, 3:] * body_q[:, 3:], axis=1, keepdims=True) < 0.0, -1.0, 1.0)
    test.assertLessEqual(np.abs(published[:, :3] - body_q[:, :3]).max(), 1.0e-6, f"{msg}body_q position")
    test.assertLessEqual(np.abs(published[:, 3:] - sign * body_q[:, 3:]).max(), 1.0e-6, f"{msg}body_q rotation")
    test.assertLessEqual(np.abs(published_qd - body_qd).max(), 1.0e-5, f"{msg}body_qd")


# step() publishes the state it leaves behind


def _check_single_kind_over_steps(test, device, make_solver, kind_name, field, other_field):
    """Request one state kind, check its array layout, then check it against the reference after every step."""
    sim = _Sim(device, make_solver)
    observables = sim.solver.observables(_state_kinds(kind_name))
    model = sim.model
    dofs = model.max_dofs_per_articulation
    expected_shape = (model.articulation_count, dofs, dofs) if field == "mass_matrix" else (model.joint_dof_count,)
    array = getattr(observables, field)
    test.assertEqual(array.shape, expected_shape)
    test.assertEqual(array.dtype, wp.float32)
    test.assertIsNone(getattr(observables, other_field))
    for step in range(5):
        sim.step(observables)
        assert_state_observables(test, model, observables, sim.state_0, f"step {step}: ")


def test_step_publishes_mass_matrix(test, device, make_solver):
    """With MASS_MATRIX requested, mass_matrix matches eval_mass_matrix on state_out after every step."""
    _check_single_kind_over_steps(test, device, make_solver, "MASS_MATRIX", "mass_matrix", "generalized_bias")


def test_step_publishes_generalized_bias(test, device, make_solver):
    """With GENERALIZED_BIAS requested, generalized_bias matches g + C q̇ on state_out after every step."""
    _check_single_kind_over_steps(test, device, make_solver, "GENERALIZED_BIAS", "generalized_bias", "mass_matrix")


def test_first_step_publishes_without_forward(test, device, make_solver):
    """The first step after construction, without forward(), publishes values describing state_out."""
    sim = _Sim(device, make_solver, seed=8)
    observables = sim.solver.observables(_state_kinds())
    sim.step(observables)
    assert_state_observables(test, sim.model, observables, sim.state_0)


# requesting state observables leaves the physics unchanged


def _build_kinematic_model(device) -> newton.Model:
    """Two kinematic free roots per world, one massless and one with inertia, each carrying a dynamic pendulum."""
    world = newton.ModelBuilder(up_axis=newton.Axis.Z)
    roots = [
        world.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity()), is_kinematic=True),
        world.add_link(
            xform=wp.transform(wp.vec3(1.0, 0.0, 1.0), wp.quat_identity()),
            mass=2.0,
            inertia=wp.mat33(np.diag([0.02, 0.03, 0.04])),
            is_kinematic=True,
        ),
    ]
    for root in roots:
        pendulum = world.add_link(
            com=wp.vec3(0.0, 0.02, -0.15), mass=0.5, inertia=wp.mat33(np.diag([0.004, 0.003, 0.002]))
        )
        joints = [
            world.add_joint_free(root, parent=-1),
            world.add_joint_revolute(
                root,
                pendulum,
                axis=newton.Axis.X,
                parent_xform=wp.transform(wp.vec3(0.05, 0.0, -0.1), wp.quat_identity()),
                child_xform=wp.transform(wp.vec3(0.0, 0.0, 0.05), wp.quat_identity()),
            ),
        ]
        world.add_articulation(joints)

    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    builder.replicate(world, WORLD_COUNT)
    return builder.finalize(device=device)


def test_step_leaves_body_state_of_state_out(test, device, make_solver):
    """With state observables requested, body_q and body_qd after every step equal FK of state_out's joint state.

    Covers a fixed-base arm, an off-COM free box in contact, and kinematic free roots (massless and with inertia)
    that move with a prescribed twist and carry dynamic pendulums.
    """
    sim = _Sim(device, make_solver)
    observables = sim.solver.observables(_state_kinds("MASS_MATRIX", "GENERALIZED_BIAS"))
    for i in range(10):
        sim.step(observables)
        assert_body_state_matches_fk(test, sim.model, sim.state_0, f"arm and free box, step {i}: ")

    model = _build_kinematic_model(device)
    solver, pipeline = make_solver(model)
    contacts = None if pipeline is None else pipeline.contacts()
    control = model.control()
    state_0, state_1 = model.state(), model.state()

    # a prescribed twist on each kinematic root and a swinging pendulum
    rng = np.random.default_rng(7)
    joint_qd = state_0.joint_qd.numpy()
    qd_start = model.joint_qd_start.numpy()
    joints_per_world = model.joint_count // WORLD_COUNT
    for w in range(WORLD_COUNT):
        for j in range(0, joints_per_world, 2):
            free, revolute = w * joints_per_world + j, w * joints_per_world + j + 1
            joint_qd[qd_start[free] : qd_start[free] + 6] = rng.uniform(-0.5, 0.5, 6)
            joint_qd[qd_start[revolute]] = rng.uniform(-2.0, 2.0)
    state_0.joint_qd.assign(joint_qd)
    newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)

    observables = solver.observables(_state_kinds("MASS_MATRIX", "GENERALIZED_BIAS"))
    for i in range(10):
        if pipeline is not None:
            pipeline.collide(state_0, contacts)
        solver.step(state_0, state_1, control, contacts, DT, observables=observables)
        state_0, state_1 = state_1, state_0
        assert_body_state_matches_fk(test, model, state_0, f"kinematic roots, step {i}: ")


def test_requesting_state_observables_keeps_physics(test, device, make_solver):
    """100 steps with the state kinds requested match 100 steps without them."""
    for free_body, atol in ((False, 1.0e-5), (True, 1.0e-4)):
        case = "with free body in contact" if free_body else "articulation only"
        plain = _Sim(device, make_solver, free_body=free_body, deterministic=True, seed=5)
        published = _Sim(device, make_solver, free_body=free_body, deterministic=True, seed=5)
        solver_name = type(plain.solver).__name__
        observables = published.solver.observables(_state_kinds())
        error = 0.0
        bitwise = True
        for _ in range(100):
            plain.step()
            published.step(observables)
            q_plain = plain.state_0.joint_q.numpy()
            q_published = published.state_0.joint_q.numpy()
            error = max(error, float(np.abs(q_published - q_plain).max()))
            bitwise &= bool(np.array_equal(q_published, q_plain))
        # report which configurations stay bit-for-bit identical
        print(
            f"state observables, {solver_name} {device} {case}: max|joint_q diff| = {error:.3e}, bitwise equal = {bitwise}"
        )
        with test.subTest(case=case, bitwise_equal=bitwise):
            test.assertTrue(np.isfinite(published.state_0.joint_q.numpy()).all())
            test.assertLessEqual(error, atol)


# graph capture


def test_captured_step_matches_eager(test, device, make_solver):
    """Replaying one captured step with the state kinds requested matches the same eager steps."""
    replays = 10
    eager = _Sim(device, make_solver, deterministic=True, seed=6)
    graph = _Sim(device, make_solver, deterministic=True, seed=6)
    eager_observables = eager.solver.observables(_state_kinds())
    graph_observables = graph.solver.observables(_state_kinds())

    def step_and_copy_back(sim, observables):
        # one substep per graph, as Isaac Lab runs it: the result is copied back into the input state
        sim.step_into(sim.state_0, sim.state_1, observables)
        sim.state_0.assign(sim.state_1)

    # the eager step before capture compiles kernels and lets the solver build its carry
    step_and_copy_back(graph, graph_observables)
    with wp.ScopedCapture(device) as capture:
        step_and_copy_back(graph, graph_observables)
    for _ in range(replays):
        wp.capture_launch(capture.graph)
    for _ in range(replays + 1):
        step_and_copy_back(eager, eager_observables)

    for name in ("joint_q", "joint_qd", "body_q", "body_qd"):
        np.testing.assert_allclose(
            getattr(graph.state_0, name).numpy(),
            getattr(eager.state_0, name).numpy(),
            rtol=0.0,
            atol=1.0e-6,
            err_msg=name,
        )
    for name in ("mass_matrix", "generalized_bias"):
        np.testing.assert_allclose(
            getattr(graph_observables, name).numpy(),
            getattr(eager_observables, name).numpy(),
            rtol=0.0,
            atol=1.0e-6,
            err_msg=name,
        )
    assert_state_observables(test, graph.model, graph_observables, graph.state_0, "after replay: ")


# forward()


def test_forward_after_external_write(test, device, make_solver):
    """forward() after writing random joint_q / joint_qd publishes the written state and refreshes the carry."""
    sim = _Sim(device, make_solver, seed=3)
    observables = sim.solver.observables(_state_kinds())
    for _ in range(3):
        sim.step(observables)

    state = sim.state_0
    _write_random_joint_state(sim.model, state, np.random.default_rng(33), lift_free_body=True)
    written_q, written_qd = state.joint_q.numpy(), state.joint_qd.numpy()
    sim.solver.forward(state, observables=observables)

    # forward() does not advance time
    np.testing.assert_allclose(state.joint_q.numpy(), written_q, rtol=0.0, atol=1.0e-6, err_msg="joint_q")
    np.testing.assert_allclose(state.joint_qd.numpy(), written_qd, rtol=0.0, atol=1.0e-6, err_msg="joint_qd")
    assert_body_state_matches_fk(test, sim.model, state, "after forward: ")
    assert_state_observables(test, sim.model, observables, state, "after forward: ")

    # the next step starts from the written state: it matches a fresh solver's first step, without state kinds
    # (no contacts here, since the box is in the air and the arm has no shapes)
    fresh = _Sim(device, make_solver, seed=3)
    fresh.state_0.joint_q.assign(written_q)
    fresh.state_0.joint_qd.assign(written_qd)
    newton.eval_fk(fresh.model, fresh.state_0.joint_q, fresh.state_0.joint_qd, fresh.state_0)
    sim.step(observables)
    fresh.step()
    for name in ("joint_q", "joint_qd"):
        np.testing.assert_allclose(
            getattr(sim.state_0, name).numpy(),
            getattr(fresh.state_0, name).numpy(),
            rtol=0.0,
            atol=1.0e-5,
            err_msg=f"step after forward: {name}",
        )
    assert_state_observables(test, sim.model, observables, sim.state_0, "step after forward: ")


def test_forward_world_mask(test, device, make_solver):
    """forward(world_mask=m) after writing only the worlds in m publishes correct values for every world."""
    sim = _Sim(device, make_solver, seed=4)
    observables = sim.solver.observables(_state_kinds())
    for _ in range(3):
        sim.step(observables)

    written_worlds = (1, 3)
    world_mask = np.zeros(WORLD_COUNT + 1, dtype=bool)
    world_mask[list(written_worlds)] = True
    state = sim.state_0
    _write_random_joint_state(sim.model, state, np.random.default_rng(44), worlds=written_worlds, lift_free_body=True)
    written_q, written_qd = state.joint_q.numpy(), state.joint_qd.numpy()
    sim.solver.forward(state, observables=observables, world_mask=wp.array(world_mask, dtype=wp.bool, device=device))

    np.testing.assert_allclose(state.joint_q.numpy(), written_q, rtol=0.0, atol=1.0e-6, err_msg="joint_q")
    np.testing.assert_allclose(state.joint_qd.numpy(), written_qd, rtol=0.0, atol=1.0e-6, err_msg="joint_qd")
    in_mask = world_mask[sim.model.body_world.numpy()]
    assert_body_state_matches_fk(test, sim.model, state, "after masked forward: ", bodies=in_mask)
    assert_state_observables(test, sim.model, observables, state, "after masked forward: ")


def test_forward_after_model_change(test, device, make_solver):
    """After a mass change, notify_model_changed() and forward() publish M and b of the new masses."""
    sim = _Sim(device, make_solver, seed=7)
    observables = sim.solver.observables(_state_kinds())
    for _ in range(3):
        sim.step(observables)
    model = sim.model
    old_mass_matrix, old_bias, _, _ = _reference(model, sim.state_0)

    # scale the mass and inertia of the third arm link and of the box, by a different factor in every world
    bodies_per_world = model.body_count // WORLD_COUNT
    mass, inertia = model.body_mass.numpy(), model.body_inertia.numpy()
    for w in range(WORLD_COUNT):
        for local in (2, FREE_BODY):
            body = w * bodies_per_world + local
            mass[body] *= 1.5 + 0.5 * w
            inertia[body] *= 1.5 + 0.5 * w
    model.body_mass.assign(mass)
    model.body_inv_mass.assign(1.0 / mass)
    model.body_inertia.assign(inertia)
    model.body_inv_inertia.assign(np.linalg.inv(inertia))
    sim.solver.notify_model_changed(newton.ModelFlags.BODY_INERTIAL_PROPERTIES)
    sim.solver.forward(sim.state_0, observables=observables)

    new_mass_matrix, new_bias, _, _ = _reference(model, sim.state_0)
    # the change must be far larger than the tolerance for this test to show anything
    for a in range(model.articulation_count):
        test.assertGreater(
            np.abs(new_mass_matrix[a] - old_mass_matrix[a]).max(),
            100.0 * MASS_MATRIX_RTOL * np.abs(new_mass_matrix[a]).max(),
        )
    test.assertGreater(np.abs(new_bias - old_bias).max(), 100.0 * BIAS_RTOL * np.abs(new_bias).max())
    assert_mass_matrix(test, model, observables.mass_matrix.numpy(), new_mass_matrix, "after model change: ")
    assert_bias(test, model, observables.generalized_bias.numpy(), new_bias, "after model change: ")

    sim.step(observables)
    assert_state_observables(test, model, observables, sim.state_0, "step after model change: ")


# unsupported configurations and solvers


def test_rk4_mujoco_rejects_state_observables(test, device):
    """MuJoCo Warp with RK4 raises a ValueError naming RK4 when the state kinds are requested."""
    model = _build_model(device)
    solver = newton.solvers.SolverMuJoCo(model, integrator="rk4")
    with test.assertRaisesRegex(ValueError, "(?i)rk4"):
        observables = solver.observables(_state_kinds())
        solver.step(model.state(), model.state(), model.control(), None, DT, observables=observables)


def test_unsupported_solvers_reject_state_observables(test, device):
    """Solvers without support reject the state kinds in observables() and validate_observables()."""
    model = _build_model(device)
    supported = newton.solvers.SolverSteel(model).observables(_state_kinds())
    for solver_type in (newton.solvers.SolverFeatherstone, newton.solvers.SolverXPBD):
        solver = solver_type(model)
        with test.subTest(solver=solver_type.__name__):
            test.assertFalse(_state_kinds() & solver.supported_observables)
            for kinds in (_state_kinds("MASS_MATRIX"), _state_kinds("GENERALIZED_BIAS"), _state_kinds()):
                with test.assertRaisesRegex(ValueError, "does not support"):
                    solver.observables(kinds)
            with test.assertRaises((TypeError, ValueError)):
                solver.validate_observables(supported)


def test_default_forward_evaluates_fk(test, device):
    """Default forward(): FK over the masked worlds, nothing else, and validation of the container."""
    model = _build_model(device)
    solver = newton.solvers.SolverFeatherstone(model)
    state = model.state()
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    _write_random_joint_state(model, state, np.random.default_rng(10), lift_free_body=True)
    stale_body_q = state.body_q.numpy()

    world_mask = np.zeros(WORLD_COUNT + 1, dtype=bool)
    world_mask[[0, 2]] = True
    solver.forward(state, world_mask=wp.array(world_mask, dtype=wp.bool, device=device))
    _, _, body_q, _ = _reference(model, state)
    in_mask = world_mask[model.body_world.numpy()]
    np.testing.assert_allclose(state.body_q.numpy()[in_mask], body_q[in_mask], rtol=0.0, atol=1.0e-6)
    np.testing.assert_array_equal(state.body_q.numpy()[~in_mask], stale_body_q[~in_mask])

    solver.forward(state)
    assert_body_state_matches_fk(test, model, state)

    foreign = newton.solvers.SolverSteel(model).observables(_state_kinds())
    with test.assertRaises((TypeError, ValueError)):
        solver.forward(state, observables=foreign)


# speculative contacts: one test in its own class, to drop or tighten once the implementation settles the path


@requires(*MUJOCO_MODULES)
def test_speculative_contacts_rejected_or_published(test, device):
    """MuJoCo Warp with speculative contacts either rejects the state kinds or publishes correct values.

    The plan prefers merging the speculative path, which already splits the step, into the published
    dynamics. Until that is decided, a ValueError naming speculative contacts is accepted as well.
    """
    model = _build_model(device)
    solver = newton.solvers.SolverMuJoCo(
        model, integrator="implicitfast", use_mujoco_contacts=False, use_speculative_contacts=True
    )
    pipeline = newton.CollisionPipeline(model, speculative_contact_gap_max=0.1)
    contacts = pipeline.contacts()
    state_in, state_out = model.state(), model.state()
    _write_random_joint_state(model, state_in, np.random.default_rng(11), lift_free_body=False)
    newton.eval_fk(model, state_in.joint_q, state_in.joint_qd, state_in)
    control = model.control()
    try:
        observables = solver.observables(_state_kinds())
        for _ in range(3):
            pipeline.collide(state_in, contacts, dt=DT)
            solver.step(state_in, state_out, control, contacts, DT, observables=observables)
            state_in, state_out = state_out, state_in
    except ValueError as error:
        test.assertRegex(str(error), "(?i)speculative")
        return
    test.assertGreater(int(contacts.rigid_contact_count.numpy()[0]), 0)
    assert_state_observables(test, model, observables, state_in)


class TestStateObservablesStep(unittest.TestCase):
    """step() with state observables requested: published values, unchanged physics and graph capture."""


class TestStateObservablesForward(unittest.TestCase):
    """forward() after external state writes, with a world mask and after model changes."""


class TestStateObservablesSupport(unittest.TestCase):
    """Rejection of unsupported configurations and solvers, and the default forward()."""


class TestStateObservablesSpeculativeContacts(unittest.TestCase):
    """MuJoCo Warp speculative contacts with state observables requested."""


devices = get_test_devices()
cuda_devices = get_cuda_test_devices()
for _solver_name, _make_solver in SOLVERS.items():
    for _func, _devices, _check_output in (
        (test_step_publishes_mass_matrix, devices, True),
        (test_step_publishes_generalized_bias, devices, True),
        (test_first_step_publishes_without_forward, devices, True),
        (test_step_leaves_body_state_of_state_out, devices, True),
        # prints which configurations stay bitwise identical
        (test_requesting_state_observables_keeps_physics, devices, False),
        (test_captured_step_matches_eager, cuda_devices, True),
    ):
        add_function_test(
            TestStateObservablesStep,
            f"{_func.__name__}_{_solver_name}",
            _func,
            devices=_devices,
            check_output=_check_output,
            make_solver=_make_solver,
        )
    for _func in (test_forward_after_external_write, test_forward_world_mask, test_forward_after_model_change):
        add_function_test(
            TestStateObservablesForward,
            f"{_func.__name__}_{_solver_name}",
            _func,
            devices=devices,
            make_solver=_make_solver,
        )
add_function_test(
    TestStateObservablesSupport,
    "test_rk4_mujoco_rejects_state_observables",
    test_rk4_mujoco_rejects_state_observables,
    devices=devices,
    requires=MUJOCO_MODULES,
)
add_function_test(
    TestStateObservablesSupport,
    "test_unsupported_solvers_reject_state_observables",
    test_unsupported_solvers_reject_state_observables,
    devices=devices,
)
add_function_test(
    TestStateObservablesSupport, "test_default_forward_evaluates_fk", test_default_forward_evaluates_fk, devices=devices
)
# speculative contacts need the MuJoCo Warp backend on CUDA
add_function_test(
    TestStateObservablesSpeculativeContacts,
    "test_speculative_contacts_rejected_or_published",
    test_speculative_contacts_rejected_or_published,
    devices=cuda_devices,
)


if __name__ == "__main__":
    unittest.main()
