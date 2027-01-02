# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Tests for eval_coriolis_matrix() and ArticulationView.eval_coriolis_matrix().

C is the Christoffel-consistent factorization, in velocity space, from the world-frame COM Jacobians of every body b:

    C = sum_b [m_b J_v,b^T J_dot_v,b + J_w,b^T (I_b J_dot_w,b + B_b J_w,b)]
    B_b = 1/2 ([w_b]x I_b - I_b [w_b]x - [I_b w_b]x)

On a chain of one-DoF joints it equals the Christoffel-symbol matrix. ``[w_b]x I_b`` in place of ``B_b`` gives the same
``C qd`` and a skew-symmetric ``M_dot - 2 C``, but differs from the Christoffel matrix by a skew-symmetric ``N`` with
``N qd = 0`` on spatial chains.

The oracles come from established APIs: ``coriolis_force = C qd`` of eval_inverse_dynamics_passive(), the skew
symmetry of ``M_dot - 2 C`` with ``M_dot`` from a central difference of eval_mass_matrix(), the Christoffel symbols of
eval_mass_matrix() on a chain of one-DoF joints, a planar two-link arm's closed form, and the definition itself with
``J_dot`` from a central difference of eval_jacobian(). Joint coordinates move along ``joint_qd`` as in
``test_point_jacobian``, whose model and helpers these tests share.
"""

from __future__ import annotations

import unittest

import numpy as np
import warp as wp

import newton
from newton.tests.test_point_jacobian import (
    MixedModel,
    _frame,
    _link,
    articulation_dofs,
    assert_close,
    central_difference,
    quat_matrix,
    quat_mul,
    quat_rotate,
    random_joint_state,
    skew,
    state_at,
)
from newton.tests.unittest_utils import add_function_test, get_test_devices

_FD_TOL = 1.0e-3
"""Error bound of a finite-difference oracle, relative to the largest reference entry (floor 1)."""

_TOL = 1.0e-4
"""Error bound of a directly evaluated oracle, relative to the largest reference entry (floor 1)."""


def _build_chain(device, armature=0.03):
    """Build a spatial fixed-base chain of one-DoF joints (revolute, prismatic, revolute, fixed, revolute, prismatic)
    with offset centers of mass, tilted joint frames and armature. Its full inertia tensors are large enough that a C
    with ``[w_b]x I_b`` in place of ``B_b`` misses the Christoffel matrix by 20 times the tolerance."""
    builder = newton.ModelBuilder()
    links = [_link(builder, i, inertia_scale=5.0) for i in range(6)]
    joints = [
        builder.add_joint_revolute(-1, links[0], axis=(0.0, 0.6, 0.8), parent_xform=_frame(0), child_xform=_frame(1)),
        builder.add_joint_prismatic(
            links[0], links[1], axis=(0.8, 0.0, 0.6), parent_xform=_frame(2), child_xform=_frame(3)
        ),
        builder.add_joint_revolute(
            links[1], links[2], axis=(0.0, 1.0, 0.0), parent_xform=_frame(4), child_xform=_frame(5)
        ),
        builder.add_joint_fixed(links[2], links[3], parent_xform=_frame(6)),
        builder.add_joint_revolute(
            links[3], links[4], axis=(1.0, 0.0, 0.0), parent_xform=_frame(7), child_xform=_frame(8)
        ),
        builder.add_joint_prismatic(
            links[4], links[5], axis=(0.0, 0.0, 1.0), parent_xform=_frame(9), child_xform=_frame(10)
        ),
    ]
    builder.add_articulation(joints)
    builder.joint_armature = [armature] * builder.joint_dof_count
    return builder.finalize(device=device)


def _coriolis_force(model, state):
    """Return ``coriolis_force`` ``(joint_dof_count,)`` of eval_inverse_dynamics_passive()."""
    force = wp.zeros(model.joint_dof_count, dtype=float, device=model.device)
    newton.eval_inverse_dynamics_passive(model, state, coriolis_force=force)
    return force.numpy().astype(np.float64)


def _times_qd(model, state, C, qd):
    """Return ``C qd`` in the flat DoF order and the force convention of eval_inverse_dynamics_passive().

    ``C`` has the eval_mass_matrix() layout, where a free joint's rows are in its parent anchor frame; its
    ``coriolis_force`` rows are in world axes, so they are rotated by that frame, as eval_inverse_dynamics_force() does.
    """
    out = np.zeros(model.joint_dof_count)
    for a in range(model.articulation_count):
        start, end = articulation_dofs(model, a)
        out[start:end] = C[a, : end - start, : end - start] @ qd[start:end]

    body_q, X_p = state.body_q.numpy().astype(np.float64), model.joint_X_p.numpy().astype(np.float64)
    parent, qd_start = model.joint_parent.numpy(), model.joint_qd_start.numpy()
    for j in np.flatnonzero(model.joint_type.numpy() == newton.JointType.FREE):
        rotation = X_p[j, 3:] if parent[j] < 0 else quat_mul(body_q[parent[j], 3:], X_p[j, 3:])
        for d in (qd_start[j], qd_start[j] + 3):
            out[d : d + 3] = quat_rotate(rotation, out[d : d + 3])
    return out


def _mass_matrix(model, state):
    """Return eval_mass_matrix() at ``state`` as float64, armature included."""
    return newton.eval_mass_matrix(model, state).numpy().astype(np.float64)


def _mass_matrix_dot(model, q, qd):
    """Return ``M_dot`` along the motion, by central differences of eval_mass_matrix()."""
    return central_difference(model, q, qd, lambda s: _mass_matrix(model, s))


def _reference_coriolis(model, q, qd):
    """Return C from its definition (see the module docstring), with the COM Jacobians of eval_jacobian() and
    ``J_dot`` by central differences. ``I_b = R_b I_b,body R_b^T`` is the inertia about the COM in world axes and
    ``w_b`` the angular velocity from ``state.body_qd``."""
    state = state_at(model, q, qd)
    J = newton.eval_jacobian(model, state).numpy().astype(np.float64)
    J_dot = central_difference(model, q, qd, lambda s: newton.eval_jacobian(model, s).numpy())
    body_q, body_qd = state.body_q.numpy().astype(np.float64), state.body_qd.numpy().astype(np.float64)
    mass, inertia = model.body_mass.numpy(), model.body_inertia.numpy().astype(np.float64)
    start, articulation = model.articulation_start.numpy(), model.joint_articulation.numpy()

    C = np.zeros((model.articulation_count, J.shape[2], J.shape[2]))
    for j, b in enumerate(model.joint_child.numpy()):
        a = articulation[j]
        rows = slice(6 * (j - start[a]), 6 * (j - start[a]) + 6)
        J_v, J_w = J[a, rows][:3], J[a, rows][3:]
        J_dot_v, J_dot_w = J_dot[a, rows][:3], J_dot[a, rows][3:]
        R, w = quat_matrix(body_q[b, 3:7]), body_qd[b, 3:]
        I_b = R @ inertia[b] @ R.T
        B_b = 0.5 * (skew(w) @ I_b - I_b @ skew(w) - skew(I_b @ w))
        C[a] += mass[b] * J_v.T @ J_dot_v + J_w.T @ (I_b @ J_dot_w + B_b @ J_w)
    return C


def _christoffel(model, q, qd):
    """Return the Christoffel-symbol matrix of a model whose joints each have one coordinate per DoF:
    ``C_ij = sum_k 1/2 (dM_ij/dq_k + dM_ik/dq_j - dM_jk/dq_i) qd_k``, with ``dM/dq_k`` by central differences."""
    n = model.joint_dof_count
    dM = np.zeros((n, n, n))  # dM[k] = dM/dq_k, over the single articulation's DoFs
    for k in range(n):
        e = np.zeros(n)
        e[k] = 1.0
        dM[k] = central_difference(model, q, e, lambda s: _mass_matrix(model, s)[0])
    gamma = 0.5 * (np.einsum("kij->ijk", dM) + np.einsum("jik->ijk", dM) - np.einsum("ijk->ijk", dM))
    return np.einsum("ijk,k->ij", gamma, qd)[None]


def _assert_skew(test, M_dot, C, label):
    """Assert ``S = M_dot - 2 C`` is skew-symmetric: ``|S + S^T| <= _FD_TOL (|M_dot| + 2 |C|)`` entrywise."""
    S = M_dot - 2.0 * C
    bound = _FD_TOL * max(1.0, np.abs(M_dot).max() + 2.0 * np.abs(C).max())
    error = np.abs(S + np.swapaxes(S, -1, -2)).max()
    test.assertLessEqual(error, bound, f"{label}: |S + S^T| {error:.3e} > {bound:.3e}")


def test_coriolis_matrix_matches_coriolis_force(test, device):
    """Over several articulations in several worlds, floating and fixed, with armature, ``C qd`` equals
    ``coriolis_force``, entries past an articulation's DoFs are zero, and a mask computes only the selected
    articulations and zeros the others."""
    model = MixedModel(device, armature=0.02).model
    q, qd = random_joint_state(model, np.random.default_rng(10))
    state = state_at(model, q, qd)
    shape = (model.articulation_count, model.max_dofs_per_articulation, model.max_dofs_per_articulation)

    C = newton.eval_coriolis_matrix(model, state)
    test.assertEqual(C.shape, shape)
    C = C.numpy().astype(np.float64)
    force = _coriolis_force(model, state)
    test.assertGreater(np.abs(force).max(), 0.1)
    assert_close(test, _times_qd(model, state, C, qd), force, _TOL, "C qd")
    for a in range(model.articulation_count):
        start, end = articulation_dofs(model, a)
        test.assertTrue(np.all(C[a, end - start :] == 0.0) and np.all(C[a, :, end - start :] == 0.0), f"padding {a}")

    selected = np.array([True, False, False, True])
    out = wp.full(shape, 7.0, dtype=float, device=device)
    returned = newton.eval_coriolis_matrix(model, state, out, mask=wp.array(selected, dtype=bool, device=device))
    test.assertIs(returned, out)
    assert_close(test, out.numpy()[selected], C[selected], _TOL, "masked C, selected")
    test.assertTrue(np.all(out.numpy()[~selected] == 0.0), "masked C, unselected articulations are not zero")


def test_coriolis_matrix_skew_symmetry_and_definition(test, device):
    """On floating and fixed articulations with revolute, prismatic, ball, D6 and free joints, ``M_dot - 2 C`` is
    skew-symmetric and C equals its definition."""
    model = MixedModel(device, world_count=1, armature=0.02).model
    for seed in (11, 12):
        q, qd = random_joint_state(model, np.random.default_rng(seed))
        C = newton.eval_coriolis_matrix(model, state_at(model, q, qd)).numpy().astype(np.float64)
        M_dot = _mass_matrix_dot(model, q, qd)
        test.assertGreater(np.abs(M_dot).max(), 0.1)
        _assert_skew(test, M_dot, C, f"seed {seed}")
        assert_close(test, C, _reference_coriolis(model, q, qd), _FD_TOL, f"seed {seed}: C vs definition")


def test_coriolis_matrix_matches_christoffel(test, device):
    """On a chain of one-DoF joints, C equals the Christoffel-symbol matrix of eval_mass_matrix()."""
    model = _build_chain(device)
    for seed in (13, 14):
        q, qd = random_joint_state(model, np.random.default_rng(seed))
        C = newton.eval_coriolis_matrix(model, state_at(model, q, qd)).numpy().astype(np.float64)
        expected = _christoffel(model, q, qd)
        test.assertGreater(np.abs(expected).max(), 0.1)
        assert_close(test, C, expected, _FD_TOL, f"seed {seed}: C vs Christoffel")


def test_coriolis_matrix_planar_two_link_closed_form(test, device):
    """A planar two-link arm matches the textbook closed form, with ``h = -m2 l1 lc2 sin(q2)``:
    ``M = [[m1 lc1^2 + m2 (l1^2 + lc2^2 + 2 l1 lc2 cos q2) + I1 + I2, m2 (lc2^2 + l1 lc2 cos q2) + I2], [., m2 lc2^2
    + I2]]`` and ``C = [[h qd2, h (qd1 + qd2)], [-h qd1, 0]]``."""
    m1, m2, l1, lc1, lc2, I1, I2 = 1.3, 0.8, 0.7, 0.35, 0.3, 0.06, 0.04
    builder = newton.ModelBuilder()
    link_1 = builder.add_link(mass=m1, com=wp.vec3(lc1, 0.0, 0.0), inertia=wp.diag(wp.vec3(0.02, 0.05, I1)))
    link_2 = builder.add_link(mass=m2, com=wp.vec3(lc2, 0.0, 0.0), inertia=wp.diag(wp.vec3(0.015, 0.03, I2)))
    joints = [
        builder.add_joint_revolute(-1, link_1, axis=newton.Axis.Z),
        builder.add_joint_revolute(
            link_1, link_2, axis=newton.Axis.Z, parent_xform=wp.transform(wp.vec3(l1, 0.0, 0.0), wp.quat_identity())
        ),
    ]
    builder.add_articulation(joints)
    builder.joint_armature = [0.0, 0.0]
    model = builder.finalize(device=device)

    rng = np.random.default_rng(15)
    for _ in range(3):
        q, qd = rng.uniform(-2.0, 2.0, 2), rng.uniform(-2.0, 2.0, 2)
        state = state_at(model, q, qd)
        c2, h = np.cos(q[1]), -m2 * l1 * lc2 * np.sin(q[1])
        M12 = m2 * (lc2**2 + l1 * lc2 * c2) + I2
        M = np.array(
            [[m1 * lc1**2 + m2 * (l1**2 + lc2**2 + 2.0 * l1 * lc2 * c2) + I1 + I2, M12], [M12, m2 * lc2**2 + I2]]
        )
        C = np.array([[h * qd[1], h * (qd[0] + qd[1])], [-h * qd[0], 0.0]])
        assert_close(test, _mass_matrix(model, state)[0], M, _TOL, "closed-form M")
        assert_close(test, newton.eval_coriolis_matrix(model, state).numpy()[0], C, _TOL, "closed-form C")


def test_coriolis_matrix_follows_model_changes(test, device):
    """After a runtime change to bodies' mass, COM and inertia in the model, C follows; armature does not enter."""
    model = _build_chain(device)
    q, qd = random_joint_state(model, np.random.default_rng(16))
    state = state_at(model, q, qd)
    before = newton.eval_coriolis_matrix(model, state).numpy().astype(np.float64)

    mass, com, inertia = model.body_mass.numpy(), model.body_com.numpy(), model.body_inertia.numpy()
    for b in (2, 5):
        mass[b] *= 2.5
        com[b] += (0.1, -0.08, 0.12)
        inertia[b] = np.array([[0.08, -0.01, 0.005], [-0.01, 0.06, 0.0], [0.005, 0.0, 0.1]])
    model.body_mass.assign(mass)
    model.body_com.assign(com)
    model.body_inertia.assign(inertia)
    state = state_at(model, q, qd, state)

    C = newton.eval_coriolis_matrix(model, state).numpy().astype(np.float64)
    test.assertGreater(np.abs(C - before).max(), 0.05)
    assert_close(test, _times_qd(model, state, C, qd), _coriolis_force(model, state), _TOL, "C qd after the change")
    assert_close(test, C, _christoffel(model, q, qd), _FD_TOL, "C vs Christoffel after the change")

    model.joint_armature.assign(np.full(model.joint_dof_count, 0.5, dtype=np.float32))
    assert_close(test, newton.eval_coriolis_matrix(model, state).numpy(), C, 1.0e-6, "C after an armature change")


def test_articulation_view_coriolis_matrix(test, device):
    """ArticulationView.eval_coriolis_matrix() equals eval_coriolis_matrix() on the view's articulations, zeros the
    others, and honors a view-local world mask."""
    model = MixedModel(device).model
    q, qd = random_joint_state(model, np.random.default_rng(17))
    state = state_at(model, q, qd)
    C_model = newton.eval_coriolis_matrix(model, state).numpy()

    for pattern in ("arm", "robot"):
        view = newton.selection.ArticulationView(model, pattern=pattern)
        inside = view.get_model_articulation_mask().numpy()
        test.assertEqual(int(inside.sum()), 2)
        C = view.eval_coriolis_matrix(state).numpy()
        assert_close(test, C[inside], C_model[inside], _TOL, f"view {pattern}")
        test.assertTrue(np.all(C[~inside] == 0.0), f"view {pattern}: articulations outside the view are not zero")

    view = newton.selection.ArticulationView(model, pattern="robot")
    out = wp.full_like(newton.eval_coriolis_matrix(model, state), 7.0)
    world_mask = wp.array([False, True], dtype=bool, device=device)
    returned = view.eval_coriolis_matrix(state, out, mask=world_mask)
    test.assertIs(returned, out)
    inside = view.get_model_articulation_mask(world_mask).numpy()
    test.assertEqual(int(inside.sum()), 1)
    assert_close(test, out.numpy()[inside], C_model[inside], _TOL, "view with a world mask")
    test.assertTrue(np.all(out.numpy()[~inside] == 0.0), "view with a world mask: unselected are not zero")


class TestCoriolisMatrix(unittest.TestCase):
    pass


devices = get_test_devices()

for _name, _func in (
    ("test_coriolis_matrix_matches_coriolis_force", test_coriolis_matrix_matches_coriolis_force),
    ("test_coriolis_matrix_skew_symmetry_and_definition", test_coriolis_matrix_skew_symmetry_and_definition),
    ("test_coriolis_matrix_matches_christoffel", test_coriolis_matrix_matches_christoffel),
    ("test_coriolis_matrix_planar_two_link_closed_form", test_coriolis_matrix_planar_two_link_closed_form),
    ("test_coriolis_matrix_follows_model_changes", test_coriolis_matrix_follows_model_changes),
    ("test_articulation_view_coriolis_matrix", test_articulation_view_coriolis_matrix),
):
    add_function_test(TestCoriolisMatrix, _name, _func, devices=devices)


if __name__ == "__main__":
    wp.clear_kernel_cache()
    unittest.main(verbosity=2)
