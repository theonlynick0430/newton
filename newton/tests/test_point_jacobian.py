# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Tests for point kinematics: point_path(), point_jacobian_func() and eval_point_jacobian().

Every oracle comes from established APIs: eval_jacobian() at the center of mass shifted to the point, the body twists
of eval_fk(), and central differences over states that eval_fk() builds at joint coordinates moved along joint_qd.
The model has two worlds, each with a fixed-base chain (revolute, prismatic, ball, fixed, revolute) and a floating tree
(a free root with a revolute-prismatic branch, a ball-D6 branch and a revolute leaf). Its bodies carry offset centers
of mass and full inertia tensors, and its joint frames are tilted.
"""

from __future__ import annotations

import unittest

import numpy as np
import warp as wp

import newton
from newton.tests.unittest_utils import add_function_test, get_test_devices

_FD_STEP = 2.0e-2
"""Central-difference step [s]; float32 states make smaller steps noisier."""

_FD_TOL = 5.0e-4
"""Error bound of a finite-difference oracle, relative to the largest reference entry (floor 1); on revolute and
prismatic chains the oracle's own error against the closed-form J_dot is below 3e-5."""

_TOL = 2.0e-5
"""Error bound of a directly evaluated oracle, relative to the largest reference entry (floor 1)."""


# --- model and states -----------------------------------------------------------------------------------------------


def _link(builder, i, inertia_scale=1.0):
    """Add a link whose mass, offset center of mass and full inertia tensor depend on ``i``."""
    inertia = wp.mat33(
        0.03 + 0.004 * i, 0.004, -0.002, 0.004, 0.025 + 0.003 * i, 0.003, -0.002, 0.003, 0.035 + 0.002 * i
    )
    return builder.add_link(
        mass=0.6 + 0.25 * i, com=wp.vec3(0.05 + 0.02 * i, -0.04, 0.03), inertia=inertia * inertia_scale
    )


def _frame(i):
    """Return a translated and tilted joint frame that depends on ``i``."""
    return wp.transform(wp.vec3(0.12, 0.04 * i - 0.1, -0.15), wp.quat_rpy(0.3 * i, -0.25, 0.15 * i))


class MixedModel:
    """Two or more worlds, each with the fixed-base ``arm`` and the floating ``robot``, and their indices by name.

    The arm is a revolute, prismatic, ball, fixed, revolute chain. The robot's free root carries a revolute-prismatic
    branch, a ball-D6 branch (one linear and two angular axes) and a revolute leaf.

    Args:
        device: Device on which to finalize the model.
        world_count: Number of worlds.
        armature: Armature of every DoF.
    """

    def __init__(self, device, world_count=2, armature=0.0):
        template = newton.ModelBuilder()
        cfg = newton.ModelBuilder.JointDofConfig
        arm = [_link(template, i) for i in range(5)]
        robot = [_link(template, 5 + i) for i in range(6)]
        self.bodies = {**{f"arm_{i}": b for i, b in enumerate(arm)}, **{f"robot_{i}": b for i, b in enumerate(robot)}}

        self.joints = {
            "arm_revolute": template.add_joint_revolute(
                -1, arm[0], axis=(0.0, 0.6, 0.8), parent_xform=_frame(0), child_xform=_frame(1)
            ),
            "arm_prismatic": template.add_joint_prismatic(
                arm[0], arm[1], axis=(0.8, 0.0, 0.6), parent_xform=_frame(2), child_xform=_frame(3)
            ),
            "arm_ball": template.add_joint_ball(arm[1], arm[2], parent_xform=_frame(4), child_xform=_frame(5)),
            "arm_fixed": template.add_joint_fixed(arm[2], arm[3], parent_xform=_frame(6)),
            "arm_tip": template.add_joint_revolute(
                arm[3], arm[4], axis=(1.0, 0.0, 0.0), parent_xform=_frame(7), child_xform=_frame(8)
            ),
        }
        template.add_articulation(list(self.joints.values()), label="arm")

        robot_joints = {
            "robot_free": template.add_joint_free(robot[0], parent_xform=_frame(9), child_xform=_frame(10)),
            "robot_revolute": template.add_joint_revolute(
                robot[0], robot[1], axis=(0.0, 0.0, 1.0), parent_xform=_frame(11)
            ),
            "robot_prismatic": template.add_joint_prismatic(
                robot[1], robot[2], axis=(0.0, 0.6, 0.8), parent_xform=_frame(12), child_xform=_frame(13)
            ),
            "robot_ball": template.add_joint_ball(robot[0], robot[3], parent_xform=_frame(14), child_xform=_frame(15)),
            "robot_d6": template.add_joint_d6(
                robot[3],
                robot[4],
                linear_axes=[cfg(axis=(1.0, 0.0, 0.0))],
                angular_axes=[cfg(axis=(1.0, 0.0, 0.0)), cfg(axis=(0.0, 0.0, 1.0))],
                parent_xform=_frame(16),
                child_xform=_frame(17),
            ),
            "robot_leaf": template.add_joint_revolute(
                robot[0], robot[5], axis=(0.0, 1.0, 0.0), parent_xform=_frame(18)
            ),
        }
        template.add_articulation(list(robot_joints.values()), label="robot")
        self.joints.update(robot_joints)
        template.joint_armature = [armature] * template.joint_dof_count

        builder = newton.ModelBuilder()
        builder.replicate(template, world_count)
        self.model = builder.finalize(device=device)
        self._counts = (template.body_count, template.joint_count)
        self._qd_start = self.model.joint_qd_start.numpy()

    def body(self, name, world):
        """Return the global index of body ``name`` in ``world``."""
        return self.bodies[name] + world * self._counts[0]

    def dof(self, name, world, k=0):
        """Return the flat ``joint_qd`` index of DoF ``k`` of joint ``name`` in ``world``."""
        return int(self._qd_start[self.joints[name] + world * self._counts[1]]) + k


def _random_quat(rng):
    """Return a uniformly random unit quaternion (xyzw)."""
    q = rng.normal(size=4)
    return q / np.linalg.norm(q)


def random_joint_state(model, rng):
    """Return random joint coordinates and velocities: angles and slides in [-1, 1], unit quaternions, speeds in [-1, 1].

    Returns:
        ``joint_q`` and ``joint_qd`` as float64 arrays.
    """
    q = model.joint_q.numpy().astype(np.float64)
    types, q_start = model.joint_type.numpy(), model.joint_q_start.numpy()
    for j, joint_type in enumerate(types):
        s, e = q_start[j], q_start[j + 1]
        if joint_type == newton.JointType.BALL:
            q[s:e] = _random_quat(rng)
        elif joint_type == newton.JointType.FREE:
            q[s : s + 3] = rng.uniform(-0.5, 0.5, 3)
            q[s + 3 : e] = _random_quat(rng)
        else:
            q[s:e] = rng.uniform(-1.0, 1.0, e - s)
    return q, rng.uniform(-1.0, 1.0, model.joint_dof_count)


def state_at(model, q, qd, state=None):
    """Write ``q`` and ``qd`` into ``state`` (a new state by default) and run eval_fk(); return the state."""
    state = model.state() if state is None else state
    state.joint_q.assign(np.asarray(q, dtype=np.float32))
    state.joint_qd.assign(np.asarray(qd, dtype=np.float32))
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    return state


# --- rigid-body math on the host (float64, quaternions xyzw) --------------------------------------------------------


def quat_mul(a, b):
    """Return the Hamilton product ``a * b``."""
    av, aw, bv, bw = a[:3], a[3], b[:3], b[3]
    return np.concatenate([aw * bv + bw * av + np.cross(av, bv), [aw * bw - av @ bv]])


def quat_rotate(q, v):
    """Rotate ``v`` by the unit quaternion ``q``: ``v + 2 w (u x v) + 2 u x (u x v)``."""
    u, w = q[:3], q[3]
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def quat_matrix(q):
    """Return the rotation matrix of the unit quaternion ``q``."""
    return np.stack([quat_rotate(q, e) for e in np.eye(3)], axis=1)


def transform_point(X, p):
    """Apply the transform ``X = [pos, quat]`` to the point ``p``."""
    return X[:3] + quat_rotate(X[3:7], p)


def skew(v):
    """Return ``[v]x``, with ``[v]x u = v x u``."""
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


def integrate_joint_q(model, q, qd, h):
    """Move the joint coordinates ``q`` by ``h`` along the joint velocities ``qd``.

    One-DoF and D6 coordinates move by ``h qd``. A ball or free joint's velocity is its angular velocity ``w`` in the
    parent anchor frame, so its quaternion becomes ``exp(h w / 2) * q``. A free joint's linear velocity is that of the
    child's center of mass ``c``, so its position moves by ``h (v - w x (c - x))``, with ``x`` the joint position.
    The result differs from the motion at constant ``qd`` by O(h^2), the same at ``+h`` and ``-h``, so it cancels in a
    central difference.
    """
    q = np.array(q, dtype=np.float64)
    types, q_start, qd_start = model.joint_type.numpy(), model.joint_q_start.numpy(), model.joint_qd_start.numpy()
    X_c, com, child = model.joint_X_c.numpy().astype(np.float64), model.body_com.numpy(), model.joint_child.numpy()
    for j, joint_type in enumerate(types):
        s, e, d = q_start[j], q_start[j + 1], qd_start[j]
        if joint_type in (newton.JointType.BALL, newton.JointType.FREE):
            w = qd[d + 3 : d + 6] if joint_type == newton.JointType.FREE else qd[d : d + 3]
            angle = np.linalg.norm(w) * h
            axis = w / max(np.linalg.norm(w), 1e-12)
            rotation = np.concatenate([np.sin(0.5 * angle) * axis, [np.cos(0.5 * angle)]])
            quat = q[e - 4 : e]
            if joint_type == newton.JointType.FREE:
                # child COM relative to the joint position, in the parent anchor frame: R_j X_c^-1 com
                com_in_joint = quat_rotate(X_c[j, 3:7] * [-1.0, -1.0, -1.0, 1.0], com[child[j]] - X_c[j, :3])
                q[s : s + 3] += h * (qd[d : d + 3] - np.cross(w, quat_rotate(quat, com_in_joint)))
            q[e - 4 : e] = quat_mul(rotation, quat)
        elif e > s:
            q[s:e] += h * qd[d : d + (e - s)]
    return q


# --- oracles --------------------------------------------------------------------------------------------------------


def _body_rows(model):
    """Map each articulated body to its articulation and its row block in eval_jacobian()."""
    start, articulation = model.articulation_start.numpy(), model.joint_articulation.numpy()
    return {
        int(b): (int(articulation[j]), j - int(start[articulation[j]])) for j, b in enumerate(model.joint_child.numpy())
    }


def articulation_dofs(model, a):
    """Return the flat ``joint_qd`` range ``(start, end)`` of articulation ``a``."""
    start, qd_start = model.articulation_start.numpy(), model.joint_qd_start.numpy()
    return int(qd_start[start[a]]), int(qd_start[start[a + 1]])


def reference_point_jacobian(model, state, bodies, offsets):
    """Return point Jacobians ``(P, 6, max_dofs)`` over each point's articulation DoFs, from eval_jacobian().

    eval_jacobian() gives ``[J_v; J_w]`` at the center of mass ``x_c``; at the point ``p = body_q * offset``
    ``J_v,p = J_v - [p - x_c]x J_w`` and ``J_w,p = J_w``.
    """
    J = newton.eval_jacobian(model, state).numpy().astype(np.float64)
    body_q, com, rows = state.body_q.numpy().astype(np.float64), model.body_com.numpy(), _body_rows(model)
    out = np.zeros((len(bodies), 6, J.shape[2]))
    for i, (b, offset) in enumerate(zip(bodies, offsets, strict=True)):
        a, k = rows[int(b)]
        J_b = J[a, 6 * k : 6 * k + 6]
        r = transform_point(body_q[b], offset) - transform_point(body_q[b], com[b])
        out[i, :3] = J_b[:3] - skew(r) @ J_b[3:]
        out[i, 3:] = J_b[3:]
    return out


def select_columns(model, J_full, bodies, dofs):
    """Return the columns of ``J_full`` (from :func:`reference_point_jacobian`) for the flat DoFs ``dofs`` ``(P, n)``.
    A DoF outside the point's articulation gives a zero column; eval_jacobian() zeroes the ones off the path inside it."""
    rows = _body_rows(model)
    out = np.zeros((len(bodies), 6, dofs.shape[1]))
    for i, b in enumerate(bodies):
        start, end = articulation_dofs(model, rows[int(b)][0])
        for c, d in enumerate(dofs[i]):
            if start <= d < end:
                out[i, :, c] = J_full[i, :, d - start]
    return out


def point_velocity(model, state, bodies, offsets):
    """Return each point's twist ``[v_p; w]`` ``(P, 6)`` from the body twists of eval_fk():
    ``v_p = v_c + w x (p - x_c)``."""
    body_q, body_qd, com = state.body_q.numpy(), state.body_qd.numpy().astype(np.float64), model.body_com.numpy()
    out = np.zeros((len(bodies), 6))
    for i, (b, offset) in enumerate(zip(bodies, offsets, strict=True)):
        r = transform_point(body_q[b], offset) - transform_point(body_q[b], com[b])
        out[i, :3] = body_qd[b, :3] + np.cross(body_qd[b, 3:], r)
        out[i, 3:] = body_qd[b, 3:]
    return out


def central_difference(model, q, qd, evaluate, h=_FD_STEP):
    """Return d/dt ``evaluate(state)`` along the motion at constant ``qd``, by Richardson-extrapolated central
    differences: ``D(h) = (f(+h) - f(-h)) / 2h`` and ``(4 D(h) - D(2h)) / 3``, whose error is O(h^4)."""

    def difference(step):
        plus = evaluate(state_at(model, integrate_joint_q(model, q, qd, step), qd))
        minus = evaluate(state_at(model, integrate_joint_q(model, q, qd, -step), qd))
        return (plus - minus) / (2.0 * step)

    return (4.0 * difference(h) - difference(2.0 * h)) / 3.0


def assert_close(test, actual, expected, tol, label):
    """Assert ``|actual - expected| <= tol * max(1, |expected|)`` entrywise, with the worst error in the message."""
    actual, expected = np.asarray(actual, dtype=np.float64), np.asarray(expected, dtype=np.float64)
    test.assertEqual(actual.shape, expected.shape, label)
    bound = tol * max(1.0, float(np.abs(expected).max(initial=0.0)))
    error = float(np.abs(actual - expected).max(initial=0.0))
    test.assertLessEqual(error, bound, f"{label}: max error {error:.3e} > {bound:.3e}")


def _pad_columns(J, width):
    """Zero-pad the columns of ``J`` ``(P, 6, n)`` to ``width``; fail if it has more."""
    if J.shape[2] > width:
        raise AssertionError(f"{J.shape[2]} Jacobian columns, more than the {width} DoFs of any articulation")
    return np.concatenate([J, np.zeros((*J.shape[:2], width - J.shape[2]))], axis=2)


def _all_points(model, rng):
    """Return every body of the model with a random offset in its frame."""
    bodies = np.arange(model.body_count, dtype=np.int32)
    return bodies, rng.uniform(-0.2, 0.2, (model.body_count, 3))


def _column_points(mixed):
    """Return points with listed DoF columns: subsets in permuted order, each with one DoF off the point's path.

    Returns:
        Bodies ``(3,)`` and their flat DoFs ``(3, 4)``.
    """
    dof = mixed.dof
    points = [
        # arm tip in world 0: a permuted subset of its path; the robot's leaf is off the path
        (
            mixed.body("arm_4", 0),
            [dof("arm_tip", 0), dof("arm_ball", 0, 2), dof("robot_leaf", 0), dof("arm_prismatic", 0)],
        ),
        # robot prismatic link in world 1: the leaf joint is a sibling branch, off the path
        (
            mixed.body("robot_2", 1),
            [dof("robot_prismatic", 1), dof("robot_leaf", 1), dof("robot_free", 1, 4), dof("robot_revolute", 1)],
        ),
        # robot D6 link in world 0: the DoF of the other world's D6 is off the path
        (
            mixed.body("robot_4", 0),
            [dof("robot_d6", 0, 2), dof("robot_d6", 1, 0), dof("robot_ball", 0, 1), dof("robot_free", 0, 0)],
        ),
    ]
    return np.array([p[0] for p in points], dtype=np.int32), np.array([p[1] for p in points], dtype=np.int32)


def _offsets(offsets, device):
    return wp.array(np.asarray(offsets, dtype=np.float32), dtype=wp.vec3, device=device)


# --- tests ----------------------------------------------------------------------------------------------------------


def test_point_jacobian_matches_eval_jacobian(test, device):
    """With ``dofs=None``, J of a point on every body equals eval_jacobian()'s COM Jacobian shifted to the point,
    in the articulation's DoF order, and ``J qd`` is the point velocity from the body twists."""
    model = MixedModel(device).model
    rng = np.random.default_rng(0)
    q, qd = random_joint_state(model, rng)
    state = state_at(model, q, qd)
    bodies, offsets = _all_points(model, rng)

    path = newton.point_path(model, bodies)
    J = newton.eval_point_jacobian(model, state, path, _offsets(offsets, device))
    test.assertEqual((J.shape[0], J.shape[1]), (model.body_count, 6))
    J = _pad_columns(J.numpy(), model.max_dofs_per_articulation)

    J_ref = reference_point_jacobian(model, state, bodies, offsets)
    assert_close(test, J, J_ref, _TOL, "point J")

    rows = _body_rows(model)
    qd_local = np.zeros((len(bodies), model.max_dofs_per_articulation))
    for i, b in enumerate(bodies):
        start, end = articulation_dofs(model, rows[int(b)][0])
        qd_local[i, : end - start] = qd[start:end]
    assert_close(
        test, np.einsum("prc,pc->pr", J, qd_local), point_velocity(model, state, bodies, offsets), _TOL, "J qd"
    )


def test_point_jacobian_listed_dofs(test, device):
    """Listed DoFs give J's columns in their order, a listed DoF off the point's path gives a zero column, and
    path DoFs that are not listed are left out."""
    mixed = MixedModel(device)
    model = mixed.model
    rng = np.random.default_rng(1)
    q, qd = random_joint_state(model, rng)
    state = state_at(model, q, qd)
    points, dofs = _column_points(mixed)
    offsets = rng.uniform(-0.2, 0.2, (len(points), 3))

    path = newton.point_path(model, points, dofs)
    J = newton.eval_point_jacobian(model, state, path, _offsets(offsets, device)).numpy()
    test.assertEqual(J.shape, (*dofs.shape[:1], 6, dofs.shape[1]))

    expected = select_columns(model, reference_point_jacobian(model, state, points, offsets), points, dofs)
    assert_close(test, J, expected, _TOL, "listed-DoF J")
    for i, c in ((0, 2), (1, 1), (2, 1)):
        test.assertTrue(np.all(J[i, :, c] == 0.0), f"point {i}: column {c} is off the path but nonzero")
        test.assertGreater(np.abs(J[i]).max(), 0.1)


def test_point_jacobian_dot_matches_finite_difference(test, device):
    """J_dot equals the central difference of J along the motion, with J from eval_jacobian() at states that
    eval_fk() builds at q(t +- h); for every body, with all articulation DoFs and with listed DoFs."""
    mixed = MixedModel(device)
    model = mixed.model
    rng = np.random.default_rng(2)
    q, qd = random_joint_state(model, rng)
    state = state_at(model, q, qd)
    all_bodies, offsets = _all_points(model, rng)

    path = newton.point_path(model, all_bodies)
    J = newton.eval_point_jacobian(model, state, path, _offsets(offsets, device))
    J_dot = wp.zeros_like(J)
    newton.eval_point_jacobian(model, state, path, _offsets(offsets, device), J, J_dot=J_dot)
    J_dot = _pad_columns(J_dot.numpy(), model.max_dofs_per_articulation)
    J_dot_ref = central_difference(model, q, qd, lambda s: reference_point_jacobian(model, s, all_bodies, offsets))
    assert_close(test, J_dot, J_dot_ref, _FD_TOL, "J_dot, all DoFs")
    test.assertGreater(np.abs(J_dot_ref).max(), 0.1)

    points, dofs = _column_points(mixed)
    offsets = offsets[points]
    path = newton.point_path(model, points, dofs)
    J_dot = wp.zeros((len(points), 6, dofs.shape[1]), dtype=float, device=device)
    newton.eval_point_jacobian(model, state, path, _offsets(offsets, device), J_dot=J_dot)
    J_dot_ref = central_difference(
        model, q, qd, lambda s: select_columns(model, reference_point_jacobian(model, s, points, offsets), points, dofs)
    )
    assert_close(test, J_dot.numpy(), J_dot_ref, _FD_TOL, "J_dot, listed DoFs")


def test_point_jdot_qd(test, device):
    """``jdot_qd`` is ``J_dot qd`` over all path DoFs, listed or not, and the central difference of the point
    twist at constant ``qd`` (q_ddot = 0); it reads velocities from ``joint_qd``, not ``body_qd``."""
    mixed = MixedModel(device)
    model = mixed.model
    rng = np.random.default_rng(3)
    q, qd = random_joint_state(model, rng)
    state = state_at(model, q, qd)
    all_bodies, offsets = _all_points(model, rng)

    accel_ref = central_difference(model, q, qd, lambda s: point_velocity(model, s, all_bodies, offsets))
    test.assertGreater(np.abs(accel_ref).max(), 0.1)

    # body twists that disagree with joint_qd must not matter
    state.body_qd.assign(np.full((model.body_count, 6), 7.0, dtype=np.float32))

    path = newton.point_path(model, all_bodies)
    J = newton.eval_point_jacobian(model, state, path, _offsets(offsets, device))
    J_dot = wp.zeros_like(J)
    jdot_qd = wp.zeros(len(all_bodies), dtype=wp.spatial_vector, device=device)
    newton.eval_point_jacobian(model, state, path, _offsets(offsets, device), J, J_dot=J_dot, jdot_qd=jdot_qd)
    J_dot, jdot_qd = J_dot.numpy().astype(np.float64), jdot_qd.numpy()

    rows = _body_rows(model)
    qd_local = np.zeros((len(all_bodies), J_dot.shape[2]))
    for i, b in enumerate(all_bodies):
        start, end = articulation_dofs(model, rows[int(b)][0])
        qd_local[i, : end - start] = qd[start:end]
    assert_close(test, jdot_qd, np.einsum("prc,pc->pr", J_dot, qd_local), _TOL, "jdot_qd vs J_dot qd")
    assert_close(test, jdot_qd, accel_ref, _FD_TOL, "jdot_qd vs central difference")

    # listed DoFs change the columns, not jdot_qd
    points, dofs = _column_points(mixed)
    listed = wp.zeros(len(points), dtype=wp.spatial_vector, device=device)
    newton.eval_point_jacobian(
        model, state, newton.point_path(model, points, dofs), _offsets(offsets[points], device), jdot_qd=listed
    )
    assert_close(test, listed.numpy(), jdot_qd[points], _TOL, "jdot_qd with listed DoFs")


def test_point_jacobian_func_in_captured_kernel(test, device):
    """point_jacobian_func() runs inside a user kernel; recorded in a CUDA graph, a replay after an in-place state
    change returns the new state's J, J_dot and jdot_qd; ``n = 0`` returns ``jdot_qd`` alone."""
    mixed = MixedModel(device)
    model = mixed.model
    rng = np.random.default_rng(4)
    points, dofs = _column_points(mixed)
    count, n = dofs.shape
    offsets = _offsets(rng.uniform(-0.2, 0.2, (count, 3)), device)
    path = newton.point_path(model, points, dofs)
    path_0 = newton.point_path(model, points, np.zeros((count, 0), dtype=np.int32))

    point = newton.point_jacobian_func(n, jdot=True)
    point_0 = newton.point_jacobian_func(0)
    test.assertIs(newton.point_jacobian_func(n, jdot=True), point)

    @wp.kernel(module="unique")
    def evaluate(
        path: newton.PointPath,
        path_0: newton.PointPath,
        body_q: wp.array[wp.transform],
        joint_q: wp.array[float],
        joint_qd: wp.array[float],
        offset: wp.array[wp.vec3],
        J: wp.array3d[float],
        J_dot: wp.array3d[float],
        jdot_qd: wp.array[wp.spatial_vector],
        jdot_qd_0: wp.array[wp.spatial_vector],
    ):
        i = wp.tid()
        J_i, jdot_qd_i, J_dot_i = point(path, i, body_q, joint_q, joint_qd, offset[i])
        _J_0, jdot_qd_0_i = point_0(path_0, i, body_q, joint_q, joint_qd, offset[i])
        for r in range(6):
            for c in range(n):
                J[i, r, c] = J_i[r, c]
                J_dot[i, r, c] = J_dot_i[r, c]
        jdot_qd[i] = jdot_qd_i
        jdot_qd_0[i] = jdot_qd_0_i

    state = state_at(model, *random_joint_state(model, rng))
    outputs = [
        wp.zeros((count, 6, n), dtype=float, device=device),
        wp.zeros((count, 6, n), dtype=float, device=device),
        wp.zeros(count, dtype=wp.spatial_vector, device=device),
        wp.zeros(count, dtype=wp.spatial_vector, device=device),
    ]

    def launch():
        wp.launch(
            evaluate,
            dim=count,
            inputs=[path, path_0, state.body_q, state.joint_q, state.joint_qd, offsets],
            outputs=outputs,
            device=device,
        )

    launch()
    before = [x.numpy().copy() for x in outputs]
    if wp.get_device(device).is_cuda:
        with wp.ScopedCapture(device=device) as capture:
            launch()

    # a new state written in place into the arrays the graph recorded
    state_at(model, *random_joint_state(model, rng), state=state)
    if wp.get_device(device).is_cuda:
        wp.capture_launch(capture.graph)
    else:
        launch()
    J, J_dot, jdot_qd, jdot_qd_0 = (x.numpy() for x in outputs)

    J_ref = newton.eval_point_jacobian(model, state, path, offsets)
    J_dot_ref = wp.zeros_like(J_ref)
    jdot_qd_ref = wp.zeros(count, dtype=wp.spatial_vector, device=device)
    newton.eval_point_jacobian(model, state, path, offsets, J_ref, J_dot=J_dot_ref, jdot_qd=jdot_qd_ref)
    offsets_np = offsets.numpy().astype(np.float64)
    expected_J = select_columns(model, reference_point_jacobian(model, state, points, offsets_np), points, dofs)

    assert_close(test, J, expected_J, _TOL, "kernel J")
    assert_close(test, J, J_ref.numpy(), _TOL, "kernel J vs eval_point_jacobian")
    assert_close(test, J_dot, J_dot_ref.numpy(), _TOL, "kernel J_dot vs eval_point_jacobian")
    assert_close(test, jdot_qd, jdot_qd_ref.numpy(), _TOL, "kernel jdot_qd vs eval_point_jacobian")
    assert_close(test, jdot_qd_0, jdot_qd, _TOL, "n = 0 jdot_qd")
    for name, old, new in zip(("J", "J_dot", "jdot_qd"), before[:3], (J, J_dot, jdot_qd), strict=True):
        test.assertGreater(np.abs(new - old).max(), 1e-2, f"{name} did not follow the new state")


def test_point_path_rejects_body_outside_articulations(test, device):
    """point_path() raises ValueError for a body outside every articulation."""
    builder = newton.ModelBuilder()
    link = _link(builder, 0)
    builder.add_articulation([builder.add_joint_revolute(-1, link, axis=newton.Axis.Z)])
    loose = _link(builder, 1)
    model = builder.finalize(device=device)

    newton.point_path(model, [link])
    with test.assertRaises(ValueError):
        newton.point_path(model, [link, loose])


class TestPointJacobian(unittest.TestCase):
    pass


devices = get_test_devices()

for _name, _func in (
    ("test_point_jacobian_matches_eval_jacobian", test_point_jacobian_matches_eval_jacobian),
    ("test_point_jacobian_listed_dofs", test_point_jacobian_listed_dofs),
    ("test_point_jacobian_dot_matches_finite_difference", test_point_jacobian_dot_matches_finite_difference),
    ("test_point_jdot_qd", test_point_jdot_qd),
    ("test_point_jacobian_func_in_captured_kernel", test_point_jacobian_func_in_captured_kernel),
    ("test_point_path_rejects_body_outside_articulations", test_point_path_rejects_body_outside_articulations),
):
    add_function_test(TestPointJacobian, _name, _func, devices=devices)


if __name__ == "__main__":
    wp.clear_kernel_cache()
    unittest.main(verbosity=2)
