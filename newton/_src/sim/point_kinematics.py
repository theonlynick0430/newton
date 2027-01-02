# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Jacobian, Jacobian time derivative and bias acceleration of points on articulated bodies."""

from __future__ import annotations

import functools

import numpy as np
import warp as wp

from .articulation import transform_2d_rotational_axes, transform_3d_rotational_axes
from .enums import JointType
from .model import Model
from .state import State


@wp.struct
class PointPath:
    """Joint paths of points on articulated bodies, read by :func:`point_jacobian_func`.

    Build it on the host with :func:`point_path`, before any CUDA graph capture. Each of the
    ``P`` points lies on one body and has its own path from the articulation root to that body
    and its own Jacobian columns. The remaining fields reference the model arrays of the same
    names, not copies, so changes to the model, such as a new :attr:`~newton.Model.body_com`, count.
    """

    body: wp.array[wp.int32]
    """Body of each point, shape [P]."""
    path: wp.array2d[wp.int32]
    """Joints from the root to each point's body, root first, padded with -1, shape [P, max_path_joints]."""
    column: wp.array2d[wp.int32]
    """Jacobian column of each DOF along each path, in path order, or -1 if the DOF is not a column,
    shape [P, max_path_dofs]."""
    column_count: int
    """Number of Jacobian columns ``n``."""
    joint_type: wp.array[wp.int32]
    joint_parent: wp.array[wp.int32]
    joint_child: wp.array[wp.int32]
    joint_q_start: wp.array[wp.int32]
    joint_qd_start: wp.array[wp.int32]
    joint_dof_dim: wp.array2d[wp.int32]
    joint_X_p: wp.array[wp.transform]
    joint_axis: wp.array[wp.vec3]
    body_com: wp.array[wp.vec3]


def _host_array(x, name: str, ndim: int) -> np.ndarray:
    x = x.numpy() if isinstance(x, wp.array) else np.asarray(x)
    if x.ndim != ndim or not np.issubdtype(x.dtype, np.integer):
        raise ValueError(f"{name} must be a {ndim}-D integer array, got shape {x.shape} and dtype {x.dtype}.")
    return x.astype(np.int64)


def point_path(model: Model, body, dofs=None) -> PointPath:
    """Build the :class:`PointPath` of points on articulated bodies.

    Every joint type of the articulation kinematics is supported, including floating bases.

    Args:
        model: The model containing the articulations.
        body: Global body index of each point, array-like of integers, shape [P]. A body may appear
            more than once, for example with different offsets.
        dofs: Jacobian columns of each point in order, as flat :attr:`~newton.State.joint_qd`
            indices, array-like of integers, shape [P, n]. A listed DOF off the point's path gives a
            zero column, and a path DOF that is not listed is not a column. If None, the columns are
            the DOFs of the point's articulation in articulation-local order, the column layout of
            :func:`~newton.eval_jacobian` and :func:`~newton.eval_mass_matrix`; ``n`` is then the
            largest DOF count among the points' articulations.

    Returns:
        The path table, whose ``path`` and ``column`` arrays can be read on the host.

    Raises:
        ValueError: If a body is out of range or outside every articulation, or ``dofs`` has the
            wrong shape, lists a DOF out of range or lists a DOF twice for one point.
    """
    body = _host_array(body, "body", 1)
    if np.any((body < 0) | (body >= model.body_count)):
        raise ValueError(f"body indices must lie in [0, {model.body_count}).")

    child = model.joint_child.numpy()
    articulation = model.joint_articulation.numpy()
    ancestor = model.joint_ancestor.numpy()
    qd_start = model.joint_qd_start.numpy()
    art_start, art_end = model.articulation_start.numpy(), model.articulation_end.numpy()

    body_joint = np.full(model.body_count, -1, dtype=np.int64)
    tree = articulation >= 0
    body_joint[child[tree]] = np.flatnonzero(tree)

    paths, arts = [], []
    for b in body:
        j = body_joint[b]
        if j < 0:
            label = model.body_label[b] if model.body_label else b
            raise ValueError(f"Body {label!r} is not part of an articulation.")
        arts.append(articulation[j])
        path = []
        while j >= 0:
            path.append(int(j))
            j = ancestor[j]
        paths.append(path[::-1])

    if dofs is None:
        art_dof_start = qd_start[art_start[arts]]
        column_count = int(np.max(qd_start[art_end[arts]] - art_dof_start, initial=0))
    else:
        dofs = _host_array(dofs, "dofs", 2)
        if dofs.shape[0] != len(body):
            raise ValueError(f"dofs has shape {dofs.shape}, expected ({len(body)}, n).")
        if np.any((dofs < 0) | (dofs >= model.joint_dof_count)):
            raise ValueError(f"dofs must lie in [0, {model.joint_dof_count}).")
        column_count = dofs.shape[1]

    path_dofs = [[d for j in path for d in range(qd_start[j], qd_start[j + 1])] for path in paths]
    table = np.full((len(body), max(map(len, paths), default=0)), -1, dtype=np.int32)
    columns = np.full((len(body), max(map(len, path_dofs), default=0)), -1, dtype=np.int32)
    for i, (path, path_dof) in enumerate(zip(paths, path_dofs, strict=True)):
        table[i, : len(path)] = path
        if dofs is None:
            columns[i, : len(path_dof)] = np.asarray(path_dof, dtype=np.int64) - art_dof_start[i]
        else:
            column_of = {int(d): c for c, d in enumerate(dofs[i])}
            if len(column_of) != column_count:
                raise ValueError(f"dofs lists a DOF more than once for point {i}.")
            columns[i, : len(path_dof)] = [column_of.get(d, -1) for d in path_dof]

    device = model.device
    out = PointPath()
    out.body = wp.array(body, dtype=wp.int32, device=device)
    out.path = wp.array(table, dtype=wp.int32, device=device)
    out.column = wp.array(columns, dtype=wp.int32, device=device)
    out.column_count = column_count
    out.joint_type = model.joint_type
    out.joint_parent = model.joint_parent
    out.joint_child = model.joint_child
    out.joint_q_start = model.joint_q_start
    out.joint_qd_start = model.joint_qd_start
    out.joint_dof_dim = model.joint_dof_dim
    out.joint_X_p = model.joint_X_p
    out.joint_axis = model.joint_axis
    out.body_com = model.body_com
    return out


@functools.cache
def point_jacobian_func(n: int, jdot: bool = False):
    """Create the device function that evaluates the Jacobian of a point on an articulated body.

    The function walks the point's path from the root once, so a kernel can inline it without
    per-step precomputed arrays, allocations or extra launches; it is usable inside CUDA graphs.
    It is cached per ``(n, jdot)``, and its signature is::

        f(path: PointPath, i: int, body_q: wp.array[wp.transform], joint_q: wp.array[float],
          joint_qd: wp.array[float], offset: wp.vec3) -> (J, jdot_qd)        # jdot=False
                                                     -> (J, jdot_qd, J_dot)  # jdot=True

    for point ``i`` of ``path`` at ``p = body_q[path.body[i]] * offset``, with ``offset`` in the
    body frame. ``J`` and ``J_dot`` are ``wp.types.matrix((6, max(n, 1)), wp.float32)``: rows
    ``[linear; angular]`` in world axes at ``p``, and column ``c`` maps the velocity of the DOF
    listed in column ``c`` of ``path`` to the point's velocity ``[p_dot; omega]`` [m/s, rad/s].
    ``J_dot`` is the time derivative of ``J`` along the motion. ``jdot_qd`` is ``J_dot @ joint_qd``
    over every path DOF, listed or not: the point's classical acceleration ``[a_p; alpha]``
    [m/s², rad/s²] at zero joint acceleration and without gravity. With ``n = 0`` there are no
    columns, only ``jdot_qd``.

    Velocities are read from ``joint_qd`` of every path joint, in its convention: for
    :attr:`~newton.JointType.BALL`, :attr:`~newton.JointType.FREE`,
    :attr:`~newton.JointType.DISTANCE` and :attr:`~newton.JointType.ROD` joints an angular velocity
    rather than a quaternion rate, and for the last three the child COM velocity. Positions are read
    from ``body_q``, which must be consistent with ``joint_q`` (see :func:`~newton.eval_fk`);
    ``joint_q`` itself is read only by D6 joints.

    With world axis ``z`` and pivot ``x`` of a DOF, and ``B`` the frame that carries the axis (the
    parent body ``P``, moved by the preceding axes of the same joint where those transport it):

    - translational DOF: ``J = [z; 0]``, ``J_dot = [z_dot; 0]``;
    - rotational DOF: ``J = [z x (p - x); z]``,
      ``J_dot = [z_dot x (p - x) + z x (p_dot - x_dot); z_dot]``;

    with ``z_dot = omega_B x z`` and ``x_dot`` the pivot's velocity. ``jdot_qd`` follows the
    recursion of classical accelerations from the root: at each pivot
    ``a_x = a_P(x) + 2 omega_P x u`` for the joint's translational velocity ``u``, then
    ``alpha_child = alpha_P + sum(z_dot * qd)`` and ``a_o = a_x + alpha x r + omega x (omega x r)``
    for the child origin at ``r`` from the pivot.

    Args:
        n: Number of Jacobian columns, :attr:`PointPath.column_count` of the paths it reads.
        jdot: Also return ``J_dot``.

    Returns:
        The Warp function.
    """
    mat_6n = wp.types.matrix(shape=(6, max(n, 1)), dtype=wp.float32)

    @wp.func(module="unique")
    def point_jacobian(
        path: PointPath,
        i: int,
        body_q: wp.array[wp.transform],
        joint_q: wp.array[float],
        joint_qd: wp.array[float],
        offset: wp.vec3,
    ):
        X_wb = body_q[path.body[i]]
        r = wp.transform_vector(X_wb, offset)
        p = wp.transform_get_translation(X_wb) + r

        # columns are written through loops over the n columns: static indices keep J in registers
        J = mat_6n()
        J_dot = mat_6n()
        w = wp.vec3(0.0)  # angular velocity of the current body
        alpha = wp.vec3(0.0)  # its angular acceleration
        acc = wp.vec3(0.0)  # classical acceleration of its origin
        vel = wp.vec3(0.0)  # velocity of its origin, for J_dot
        origin = wp.vec3(0.0)
        slot = int(0)  # index of the current path DOF

        for k in range(path.path.shape[1]):
            j = path.path[i, k]
            if j < 0:
                break

            # move to the parent's point at the joint anchor
            X_wj = path.joint_X_p[j]
            if path.joint_parent[j] >= 0:
                X_wj = body_q[path.joint_parent[j]] * X_wj
            anchor = wp.transform_get_translation(X_wj)
            d = anchor - origin
            acc = acc + wp.cross(alpha, d) + wp.cross(w, wp.cross(w, d))
            if wp.static(jdot):
                vel = vel + wp.cross(w, d)

            pivot = anchor
            coriolis = wp.vec3(0.0)
            qd_start = path.joint_qd_start[j]
            type = path.joint_type[j]
            if type == JointType.REVOLUTE:
                z = wp.transform_vector(X_wj, path.joint_axis[qd_start])
                top = wp.cross(z, p - anchor)
                if wp.static(jdot):
                    z_dot = wp.cross(w, z)
                    top_dot = wp.cross(z_dot, p - anchor) - wp.cross(z, vel)
                column = path.column[i, slot]
                for c in range(n):
                    if column == c:
                        for row in range(3):
                            J[row, c] = top[row]
                            J[row + 3, c] = z[row]
                            if wp.static(jdot):
                                J_dot[row, c] = top_dot[row]
                                J_dot[row + 3, c] = z_dot[row]
                wz = z * joint_qd[qd_start]
                alpha = alpha + wp.cross(w, wz)
                w = w + wz
                slot += 1
            elif type == JointType.PRISMATIC:
                z = wp.transform_vector(X_wj, path.joint_axis[qd_start])
                u = z * joint_qd[qd_start]
                coriolis = 2.0 * wp.cross(w, u)
                if wp.static(jdot):
                    z_dot = wp.cross(w, z)
                    vel = vel + u
                column = path.column[i, slot]
                for c in range(n):
                    if column == c:
                        for row in range(3):
                            J[row, c] = z[row]
                            if wp.static(jdot):
                                J_dot[row, c] = z_dot[row]
                slot += 1
            elif type != JointType.FIXED:
                # BALL, D6, FREE, DISTANCE and ROD, with the axes of jcalc_motion_subspace
                lin_count = path.joint_dof_dim[j, 0]
                ang_count = path.joint_dof_dim[j, 1]
                q_start = path.joint_q_start[j]
                R = wp.transform_get_rotation(X_wj)
                is_d6 = type == JointType.D6

                # rotational axes pivot about the translated anchor (D6) or the child COM (FREE)
                if is_d6:
                    pos = wp.vec3(0.0)
                    for e in range(lin_count):
                        pos = pos + path.joint_axis[qd_start + e] * joint_q[q_start + e]
                    pivot = wp.transform_point(X_wj, pos)
                elif type != JointType.BALL:
                    child = path.joint_child[j]
                    pivot = wp.transform_point(body_q[child], path.body_com[child])
                d = pivot - anchor
                acc = acc + wp.cross(alpha, d) + wp.cross(w, wp.cross(w, d))
                if wp.static(jdot):
                    vel = vel + wp.cross(w, d)

                # Translational axes are fixed in the parent and come first, so vel is the pivot's velocity
                # at the rotational axes. D6 rotational axes are transported by the preceding ones, the
                # others are fixed in the parent.
                w_axis = w
                w_rel = wp.vec3(0.0)
                for e in range(lin_count + ang_count):
                    qd = joint_qd[qd_start + e]
                    top = wp.vec3(0.0)
                    bottom = wp.vec3(0.0)
                    top_dot = wp.vec3(0.0)
                    bottom_dot = wp.vec3(0.0)
                    if e < lin_count:
                        axis = wp.vec3(float(e == 0), float(e == 1), float(e == 2))
                        if is_d6:
                            axis = path.joint_axis[qd_start + e]
                        z = wp.quat_rotate(R, axis)
                        top = z
                        coriolis = coriolis + 2.0 * wp.cross(w, z * qd)
                        if wp.static(jdot):
                            top_dot = wp.cross(w, z)
                            vel = vel + z * qd
                    else:
                        ea = e - lin_count
                        axis = wp.vec3(float(ea == 0), float(ea == 1), float(ea == 2))
                        if is_d6:
                            iqd = qd_start + lin_count
                            iq = q_start + lin_count
                            axis = path.joint_axis[iqd]
                            if ang_count == 2:
                                a0, a1 = transform_2d_rotational_axes(
                                    path.joint_axis[iqd], path.joint_axis[iqd + 1], joint_q[iq]
                                )
                                axis = wp.where(ea == 0, a0, a1)
                            elif ang_count == 3:
                                a0, a1, a2 = transform_3d_rotational_axes(
                                    path.joint_axis[iqd],
                                    path.joint_axis[iqd + 1],
                                    path.joint_axis[iqd + 2],
                                    joint_q[iq],
                                    joint_q[iq + 1],
                                )
                                axis = wp.where(ea == 0, a0, wp.where(ea == 1, a1, a2))
                        z = wp.quat_rotate(R, axis)
                        z_dot = wp.cross(w_axis, z)
                        top = wp.cross(z, p - pivot)
                        bottom = z
                        if wp.static(jdot):
                            top_dot = wp.cross(z_dot, p - pivot) - wp.cross(z, vel)
                            bottom_dot = z_dot
                        alpha = alpha + z_dot * qd
                        w_rel = w_rel + z * qd
                        if is_d6:
                            w_axis = w_axis + z * qd
                    column = path.column[i, slot]
                    for c in range(n):
                        if column == c:
                            for row in range(3):
                                J[row, c] = top[row]
                                J[row + 3, c] = bottom[row]
                                if wp.static(jdot):
                                    J_dot[row, c] = top_dot[row]
                                    J_dot[row + 3, c] = bottom_dot[row]
                    slot += 1
                w = w + w_rel

            # move to the child origin, from the pivot, which is fixed in the child
            child_origin = wp.transform_get_translation(body_q[path.joint_child[j]])
            r_c = child_origin - pivot
            acc = acc + wp.cross(alpha, r_c) + wp.cross(w, wp.cross(w, r_c)) + coriolis
            if wp.static(jdot):
                vel = vel + wp.cross(w, r_c)
            origin = child_origin

        jdot_qd = wp.spatial_vector(acc + wp.cross(alpha, r) + wp.cross(w, wp.cross(w, r)), alpha)
        if wp.static(jdot):
            # the z x p_dot part of the rotational columns, now that p_dot is known
            p_dot = vel + wp.cross(w, r)
            for c in range(n):
                z_p = wp.cross(wp.vec3(J[3, c], J[4, c], J[5, c]), p_dot)
                for e in range(3):
                    J_dot[e, c] = J_dot[e, c] + z_p[e]
            return J, jdot_qd, J_dot
        else:
            return J, jdot_qd

    return point_jacobian


@functools.cache
def _point_jacobian_kernel(n: int, jdot: bool):
    f = point_jacobian_func(n, jdot)

    @wp.kernel(enable_backward=False, module="unique")
    def eval_point_jacobian_kernel(
        path: PointPath,
        body_q: wp.array[wp.transform],
        joint_q: wp.array[float],
        joint_qd: wp.array[float],
        offset: wp.array[wp.vec3],
        # outputs
        J_out: wp.array3d[float],
        J_dot_out: wp.array3d[float],
        jdot_qd_out: wp.array[wp.spatial_vector],
    ):
        i = wp.tid()
        if wp.static(jdot):
            J, jdot_qd, J_dot = f(path, i, body_q, joint_q, joint_qd, offset[i])
            for row in range(6):
                for c in range(n):
                    J_dot_out[i, row, c] = J_dot[row, c]
        else:
            J, jdot_qd = f(path, i, body_q, joint_q, joint_qd, offset[i])
        for row in range(6):
            for c in range(n):
                J_out[i, row, c] = J[row, c]
        if jdot_qd_out:
            jdot_qd_out[i] = jdot_qd

    return eval_point_jacobian_kernel


def eval_point_jacobian(
    model: Model,
    state: State,
    path: PointPath,
    offset: wp.array[wp.vec3],
    J: wp.array3d[float] | None = None,
    *,
    J_dot: wp.array3d[float] | None = None,
    jdot_qd: wp.array[wp.spatial_vector] | None = None,
) -> wp.array3d[float]:
    """Evaluate the Jacobian of the points of a :class:`PointPath`.

    Launches the function of :func:`point_jacobian_func` once per point, so the results and
    conventions are the same: rows ``[linear; angular]`` in world axes at each point, columns the
    DOFs of ``path``. ``state.body_q`` must be consistent with ``state.joint_q`` (see
    :func:`~newton.eval_fk`); velocities are read from ``state.joint_qd``.

    Args:
        model: The model the path was built from.
        state: The state providing ``body_q``, ``joint_q`` and ``joint_qd``.
        path: The points and their Jacobian columns, from :func:`point_path`.
        offset: Position of each point in its body frame [m], shape [P], dtype :class:`warp.vec3`.
        J: Optional output Jacobian, shape [P, 6, n], dtype float. If None, allocates it.
        J_dot: Optional output time derivative of ``J``, shape [P, 6, n], dtype float. Computed
            only when passed.
        jdot_qd: Optional output bias acceleration ``J_dot @ joint_qd`` over every path DOF
            ``[a_p; alpha]`` [m/s², rad/s²], shape [P], dtype :class:`warp.spatial_vector`.
            Computed only when passed.

    Returns:
        The Jacobian ``J``.

    Raises:
        ValueError: If an input or output has an unexpected shape.
    """
    count, n = path.body.shape[0], path.column_count
    if offset.shape != (count,):
        raise ValueError(f"offset has shape {offset.shape}, expected {(count,)}.")
    if J is None:
        J = wp.empty((count, 6, n), dtype=float, device=model.device)
    for name, array, shape in (
        ("J", J, (count, 6, n)),
        ("J_dot", J_dot, (count, 6, n)),
        ("jdot_qd", jdot_qd, (count,)),
    ):
        if array is not None and array.shape != shape:
            raise ValueError(f"{name} has shape {array.shape}, expected {shape}.")
    if count == 0:
        return J

    wp.launch(
        _point_jacobian_kernel(n, J_dot is not None),
        dim=count,
        inputs=[path, state.body_q, state.joint_q, state.joint_qd, offset],
        outputs=[J, J_dot, jdot_qd],
        device=model.device,
    )
    return J
