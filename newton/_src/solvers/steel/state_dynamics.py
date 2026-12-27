# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""State observables of :class:`~newton.solvers.SolverSteel`: the joint-space mass matrix and generalized bias.

Both describe the state a step leaves behind, or the state passed to ``forward()``. They are
evaluated from the solver's first-stage terms of that state: forward kinematics, motion
subspaces ``S``, body twists ``v`` and velocity-product accelerations ``a``, spatial inertias
``I``, bias wrenches ``f = I a + v x* (I v) - f_g`` and the composite inertias ``I^c`` of the
composite rigid body algorithm, all about the articulation origin:

    M[r, c] = S_r^T I^c(j) S_c + armature_c [r == c]   (j owns DOF c; r is a DOF of j or of an ancestor of j)
    b_j     = S_j^T sum_{k in subtree(j)} f_k           = (C(q, qd) qd + g(q))_j

which is the recursive Newton-Euler backward pass at zero joint acceleration. The solver's
dynamics take the linear acceleration of a FREE or DISTANCE root as the spatial acceleration
at its center of mass, while ``joint_qd`` holds the COM velocity, whose rate is larger by
``t = omega x v`` (the integrator adds it back). The bias in the ``joint_qd`` convention is
therefore ``b - H t``: every body wrench loses ``I_k da``, with ``da = S_lin t`` the uniform
spatial acceleration ``t`` gives the tree. Like ``joint_f``, the six bias entries of such a root
are a COM wrench in world axes, so they are rotated by the root's ``joint_X_p``, whereas the mass
matrix keeps the parent-anchor axes of ``joint_qd``, as in :func:`~newton.eval_mass_matrix`. When the solver
can carry these terms, it forms them once, at the end of a step, from the integrated
coordinates, and the next step starts from them instead of re-deriving them.
"""

from dataclasses import dataclass

import warp as wp

from ...core.reset import reset_world_selected
from ...sim import JointType, State
from .friction_patches import WARP_DETERMINISM_OFF
from .kernels import eval_rigid_fk_kinematics, finalize_body_dynamics

# the kernels write disjoint entries without atomics, so Steel's ordering needs no deterministic lowering
wp.set_module_options({"enable_backward": False, **WARP_DETERMINISM_OFF})


@wp.kernel(enable_backward=False)
def select_world_articulations(
    world_mask: wp.array[wp.bool],
    world_count: int,
    articulation_world: wp.array[int],
    # outputs
    select: wp.array[int],
    skip: wp.array[int],
):
    """Select the articulations of the worlds a ``(world_count + 1,)`` mask selects; ``skip`` is the complement."""
    tid = wp.tid()
    if reset_world_selected(articulation_world[tid], world_mask, world_count):
        select[tid] = 1
        skip[tid] = 0
    else:
        select[tid] = 0
        skip[tid] = 1


@wp.kernel(enable_backward=False)
def eval_articulation_bias_forces(
    articulation_start: wp.array[int],
    articulation_joint_end: wp.array[int],
    joint_type: wp.array[int],
    joint_parent: wp.array[int],
    joint_child: wp.array[int],
    joint_qd_start: wp.array[int],
    joint_dof_dim: wp.array2d[int],
    joint_X_p: wp.array[wp.transform],
    joint_qd: wp.array[float],
    joint_S_s: wp.array[wp.spatial_vector],
    body_I_s: wp.array[wp.spatial_matrix],
    body_f_s: wp.array[wp.spatial_vector],
    articulation_select: wp.array[int],
    # scratch
    body_ft_s: wp.array[wp.spatial_vector],
    # outputs
    bias: wp.array[float],
):
    """Write ``b_j = S_j^T sum_{k in subtree(j)} (f_k - I_k da)`` for the DOFs of each selected articulation.

    ``da`` is the spatial acceleration of the COM-velocity rate ``omega x v`` of a FREE or DISTANCE
    root, zero otherwise; the root's six entries are then rotated from parent-anchor to world axes,
    the ``joint_f`` convention. One thread per articulation visits its tree joints children first,
    accumulating each body's subtree wrench in ``body_ft_s``.
    """
    articulation = wp.tid()
    if articulation_select[articulation] == 0:
        return
    start = articulation_start[articulation]
    end = articulation_joint_end[articulation]
    if start == end:
        return
    root_type = joint_type[start]
    free_root = joint_parent[start] < 0 and (root_type == JointType.FREE or root_type == JointType.DISTANCE)
    da = wp.spatial_vector()
    if free_root:
        d = joint_qd_start[start]
        t = wp.cross(
            wp.vec3(joint_qd[d + 3], joint_qd[d + 4], joint_qd[d + 5]),
            wp.vec3(joint_qd[d + 0], joint_qd[d + 1], joint_qd[d + 2]),
        )
        da = joint_S_s[d + 0] * t[0] + joint_S_s[d + 1] * t[1] + joint_S_s[d + 2] * t[2]
    for i in range(start, end):
        body_ft_s[joint_child[i]] = wp.spatial_vector()
    for offset in range(end - start):
        i = end - offset - 1
        child = joint_child[i]
        f_s = body_f_s[child] - body_I_s[child] * da + body_ft_s[child]
        dof_start = joint_qd_start[i]
        for dof in range(dof_start, dof_start + joint_dof_dim[i, 0] + joint_dof_dim[i, 1]):
            bias[dof] = wp.dot(joint_S_s[dof], f_s)
        parent = joint_parent[i]
        if parent >= 0:
            body_ft_s[parent] = body_ft_s[parent] + f_s
    if free_root:
        # joint_f holds a FREE or DISTANCE root's wrench in world axes, its qd in parent-anchor axes
        d = joint_qd_start[start]
        rotation = wp.transform_get_rotation(joint_X_p[start])
        force = wp.quat_rotate(rotation, wp.vec3(bias[d + 0], bias[d + 1], bias[d + 2]))
        torque = wp.quat_rotate(rotation, wp.vec3(bias[d + 3], bias[d + 4], bias[d + 5]))
        for k in range(3):
            bias[d + k] = force[k]
            bias[d + 3 + k] = torque[k]


@wp.kernel(enable_backward=False)
def eval_articulation_mass_matrix_crba(
    articulation_start: wp.array[int],
    articulation_joint_end: wp.array[int],
    joint_ancestor: wp.array[int],
    joint_child: wp.array[int],
    joint_qd_start: wp.array[int],
    joint_S_s: wp.array[wp.spatial_vector],
    body_I_s: wp.array[wp.spatial_matrix],
    body_I_c: wp.array[wp.spatial_matrix],
    is_free_rigid: wp.array[int],
    joint_armature: wp.array[float],
    articulation_select: wp.array[int],
    # outputs
    mass_matrix: wp.array3d[float],
):
    """Fill one column ``c`` of a selected articulation's mass matrix, with armature on the diagonal.

    One thread per (articulation, column). ``H[r, c] = S_r^T I^c S_c`` for every DOF ``r`` of the joint
    owning ``c`` and of its ancestors; a single-body free articulation's composite inertia is its body
    inertia. Entries between different branches are never written, so they keep their zero.
    """
    articulation, col = wp.tid()
    if articulation_select[articulation] == 0:
        return
    joint_start = articulation_start[articulation]
    joint_end = articulation_joint_end[articulation]
    dof_start = joint_qd_start[joint_start]
    if col >= joint_qd_start[joint_end] - dof_start:
        return
    dof_c = dof_start + col
    j = joint_start
    while joint_qd_start[j + 1] <= dof_c:
        j += 1
    inertia = body_I_c[joint_child[j]]
    if is_free_rigid[articulation] != 0:
        inertia = body_I_s[joint_child[j]]
    F = inertia * joint_S_s[dof_c]
    a = j
    while a >= joint_start:
        for dof_r in range(joint_qd_start[a], joint_qd_start[a + 1]):
            # Within the owning joint the thread of the larger column stores the pair.
            if a != j or dof_r <= dof_c:
                h = wp.dot(joint_S_s[dof_r], F)
                if dof_r == dof_c:
                    h += joint_armature[dof_c]
                row = dof_r - dof_start
                mass_matrix[articulation, row, col] = h
                mass_matrix[articulation, col, row] = h
        a = joint_ancestor[a]


@dataclass
class _FirstStageTerms:
    """First-stage terms of one state, laid out as the solver's own buffers."""

    body_q: wp.array[wp.transform] | None
    """Body poses; ``None`` writes the poses of the evaluated state."""
    body_qd: wp.array[wp.spatial_vector] | None
    """Body COM twists; ``None`` writes the twists of the evaluated state."""
    body_q_com: wp.array[wp.transform]
    articulation_origin: wp.array[wp.vec3]
    joint_S_s: wp.array[wp.spatial_vector]
    body_v_s: wp.array[wp.spatial_vector]
    body_a_s: wp.array[wp.spatial_vector]
    body_I_s: wp.array[wp.spatial_matrix]
    body_f_s: wp.array[wp.spatial_vector]
    body_I_c: wp.array[wp.spatial_matrix]
    body_ft_s: wp.array[wp.spatial_vector]


class _StateDynamics:
    """Publish the state observables of a :class:`SolverSteel` and track whether its first-stage terms are carried.

    With the carry, :meth:`refresh` writes the terms into the solver's own buffers and the state's
    ``body_q`` and ``body_qd``; the next step skips its first-stage kinematics, bias wrenches and
    composite inertias while :attr:`dirty` is clear. Without it, :meth:`refresh` writes them into
    scratch buffers and leaves the state as the step published it.
    """

    def __init__(self, carry_supported: bool):
        # The solver is passed to each call rather than kept, so the solver owns this object without a cycle.
        self.carry_supported = carry_supported
        # Whether some articulation may lack carried terms for the next input state. Host-side: a step
        # captured while it is set recomputes the terms on every replay.
        self.dirty = True
        self._allocated = False

    def allocate(self, model) -> None:
        """Allocate the masks and, without the carry, the scratch terms; idempotent, called before any capture."""
        if self._allocated:
            return
        device = model.device
        count = model.articulation_count
        self.articulation_all = wp.ones(count, dtype=wp.int32, device=device)
        self.body_all = wp.ones(model.body_count, dtype=wp.int32, device=device)
        self.articulation_none = wp.zeros(count, dtype=wp.int32, device=device)
        self.select = wp.zeros(count, dtype=wp.int32, device=device)
        self.skip = wp.zeros(count, dtype=wp.int32, device=device)
        self.computed = wp.zeros(count, dtype=wp.int32, device=device)
        self.scratch = None
        if not self.carry_supported:
            bodies, dofs = model.body_count, model.joint_dof_count
            self.scratch = _FirstStageTerms(
                body_q=wp.empty(bodies, dtype=wp.transform, device=device),
                body_qd=wp.empty(bodies, dtype=wp.spatial_vector, device=device),
                body_q_com=wp.empty(bodies, dtype=wp.transform, device=device),
                articulation_origin=wp.empty(count, dtype=wp.vec3, device=device),
                joint_S_s=wp.zeros(dofs, dtype=wp.spatial_vector, device=device),
                body_v_s=wp.zeros(bodies, dtype=wp.spatial_vector, device=device),
                body_a_s=wp.zeros(bodies, dtype=wp.spatial_vector, device=device),
                body_I_s=wp.zeros(bodies, dtype=wp.spatial_matrix, device=device),
                body_f_s=wp.zeros(bodies, dtype=wp.spatial_vector, device=device),
                body_I_c=wp.zeros(bodies, dtype=wp.spatial_matrix, device=device),
                body_ft_s=wp.zeros(bodies, dtype=wp.spatial_vector, device=device),
            )
        self._allocated = True

    def _terms(self, solver) -> _FirstStageTerms:
        """Return the buffers :meth:`refresh` writes: the solver's own with the carry, scratch without."""
        if self.scratch is not None:
            return self.scratch
        return _FirstStageTerms(
            body_q=None,
            body_qd=None,
            body_q_com=solver._body_q_com,
            articulation_origin=solver._articulation_origin,
            joint_S_s=solver._joint_S_s,
            body_v_s=solver._body_v_s,
            body_a_s=solver._body_a_s,
            body_I_s=solver._body_I_s,
            body_f_s=solver._body_f_s,
            body_I_c=solver._body_I_c,
            body_ft_s=solver._body_ft_s,
        )

    def refresh(self, solver, state: State, observables, *, world_mask: wp.array[wp.bool] | None = None) -> None:
        """Evaluate the first-stage terms of ``state`` and publish the state observables ``observables`` requests.

        Args:
            solver: The :class:`SolverSteel` that owns this object.
            state: State whose ``joint_q`` and ``joint_qd`` are evaluated. With the carry, its ``body_q`` and
                ``body_qd`` are rewritten from the solver's kinematics.
            observables: Container requesting at least one state observable.
            world_mask: Normalized ``(world_count + 1,)`` mask of the worlds to evaluate, or ``None`` for all.
                Unselected articulations keep their terms and published values.
        """
        model = solver.model
        if not model.articulation_count or not model.joint_count:
            return
        self.allocate(model)
        kinds = solver.ObservableKind
        publish_mass_matrix = observables.is_requested(kinds.MASS_MATRIX)
        publish_bias = observables.is_requested(kinds.GENERALIZED_BIAS)
        if world_mask is None:
            select, skip = self.articulation_all, self.articulation_none
        else:
            select, skip = self.select, self.skip
            wp.launch(
                select_world_articulations,
                dim=model.articulation_count,
                inputs=[world_mask, int(model.world_count), solver._articulation_model_world],
                outputs=[select, skip],
                device=model.device,
            )
        terms = self._terms(solver)
        if self.scratch is None and solver._reuse_kinematics_enabled:
            # The reuse_kinematics carry names the state its terms describe; these terms replace them.
            solver._fk_id_valid.zero_()
        body_q = state.body_q if terms.body_q is None else terms.body_q
        body_qd = state.body_qd if terms.body_qd is None else terms.body_qd

        wp.launch(
            eval_rigid_fk_kinematics,
            dim=model.articulation_count,
            inputs=[
                model.articulation_start,
                solver._articulation_joint_end,
                model.joint_type,
                model.joint_parent,
                model.joint_child,
                model.joint_q_start,
                model.joint_qd_start,
                state.joint_q,
                state.joint_qd,
                model.joint_X_p,
                model.joint_X_c,
                solver._body_X_com,
                model.joint_axis,
                model.joint_dof_dim,
                model.body_com,
                self.articulation_all,
                skip,
            ],
            outputs=[
                body_q,
                terms.body_q_com,
                terms.articulation_origin,
                terms.joint_S_s,
                terms.body_v_s,
                terms.body_a_s,
                self.computed,
            ],
            block_dim=16,
            device=model.device,
        )
        # Every body inertia is materialized, as the next step's mass refresh may read any of them.
        wp.launch(
            finalize_body_dynamics,
            dim=model.body_count,
            inputs=[
                solver._body_to_articulation,
                body_q,
                terms.body_q_com,
                model.body_com,
                model.body_mass,
                model.body_inertia,
                solver._is_free_rigid,
                terms.articulation_origin,
                1,
                0,
                model.body_world,
                model.gravity,
                terms.body_v_s,
                terms.body_a_s,
                self.body_all,
                skip,
            ],
            outputs=[terms.body_I_s, solver._body_inertia_terms, terms.body_f_s, body_qd],
            device=model.device,
        )
        if publish_mass_matrix or self.scratch is None:
            # The carried composite inertias replace the next step's own reduction.
            solver._launch_composite_inertia(terms.body_I_s, select, terms.body_I_c)
        if publish_bias:
            wp.launch(
                eval_articulation_bias_forces,
                dim=model.articulation_count,
                inputs=[
                    model.articulation_start,
                    solver._articulation_joint_end,
                    model.joint_type,
                    model.joint_parent,
                    model.joint_child,
                    model.joint_qd_start,
                    model.joint_dof_dim,
                    model.joint_X_p,
                    state.joint_qd,
                    terms.joint_S_s,
                    terms.body_I_s,
                    terms.body_f_s,
                    select,
                ],
                outputs=[terms.body_ft_s, observables.generalized_bias],
                device=model.device,
            )
        if publish_mass_matrix:
            wp.launch(
                eval_articulation_mass_matrix_crba,
                dim=(model.articulation_count, model.max_dofs_per_articulation),
                inputs=[
                    model.articulation_start,
                    solver._articulation_joint_end,
                    model.joint_ancestor,
                    model.joint_child,
                    model.joint_qd_start,
                    terms.joint_S_s,
                    terms.body_I_s,
                    terms.body_I_c,
                    solver._is_free_rigid,
                    model.joint_armature,
                    select,
                ],
                outputs=[observables.mass_matrix],
                device=model.device,
            )
