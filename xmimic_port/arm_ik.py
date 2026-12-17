"""JAX-jitted Forward Kinematics, Geometric Jacobian & DLS IK for Dual 7-DoF Tianji Arms.

Exact mathematical port of `virtuoso_sharpa/env/arm_ik.py` so wrist-action -> arm-joint
kinematics match MuJoCo (`left_palm`, `right_palm`) and the PyTorch baseline to < 1e-6.
"""

from __future__ import annotations

import json
import pathlib

import jax
import jax.numpy as jnp
import numpy as np

from .config import NUM_ARM_JOINTS, NUM_ARM_JOINTS_PER_SIDE


def quat_wxyz_to_rotmat(q: jnp.ndarray) -> jnp.ndarray:
    """Convert unit quaternions `(..., 4)` in MuJoCo `(w, x, y, z)` order to `(..., 3, 3)`."""
    q = q / jnp.maximum(jnp.linalg.norm(q, axis=-1, keepdims=True), 1e-12)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z

    r00 = 1.0 - 2.0 * (yy + zz)
    r01 = 2.0 * (xy - wz)
    r02 = 2.0 * (xz + wy)
    r10 = 2.0 * (xy + wz)
    r11 = 1.0 - 2.0 * (xx + zz)
    r12 = 2.0 * (yz - wx)
    r20 = 2.0 * (xz - wy)
    r21 = 2.0 * (yz + wx)
    r22 = 1.0 - 2.0 * (xx + yy)

    return jnp.stack(
        [
            jnp.stack([r00, r01, r02], axis=-1),
            jnp.stack([r10, r11, r12], axis=-1),
            jnp.stack([r20, r21, r22], axis=-1),
        ],
        axis=-2,
    )


_HIGH = jax.lax.Precision.HIGHEST


def _mm(a: jnp.ndarray, b: jnp.ndarray) -> jnp.ndarray:
    return jnp.matmul(a, b, precision=_HIGH)


def _mv(R: jnp.ndarray, v: jnp.ndarray) -> jnp.ndarray:
    return jnp.einsum("...ij,...j->...i", R, v, precision=_HIGH)


def rotvec_to_rotmat(rotvec: jnp.ndarray) -> jnp.ndarray:
    """Rodrigues formula: axis-angle `(..., 3)` -> rotation matrix `(..., 3, 3)`."""
    theta_sq = jnp.sum(rotvec * rotvec, axis=-1, keepdims=True)
    theta = jnp.sqrt(jnp.maximum(theta_sq, 1e-24))
    small = theta < 1e-4
    sin_over_t = jnp.where(
        small,
        1.0 - theta_sq / 6.0 + (theta_sq * theta_sq) / 120.0,
        jnp.sin(theta) / jnp.maximum(theta, 1e-8),
    )
    one_minus_cos_over_t2 = jnp.where(
        small,
        0.5 - theta_sq / 24.0 + (theta_sq * theta_sq) / 720.0,
        (1.0 - jnp.cos(theta)) / jnp.maximum(theta_sq, 1e-12),
    )

    rx, ry, rz = rotvec[..., 0], rotvec[..., 1], rotvec[..., 2]
    zero = jnp.zeros_like(rx)
    K = jnp.stack(
        [
            jnp.stack([zero, -rz, ry], axis=-1),
            jnp.stack([rz, zero, -rx], axis=-1),
            jnp.stack([-ry, rx, zero], axis=-1),
        ],
        axis=-2,
    )
    eye = jnp.broadcast_to(jnp.eye(3, dtype=rotvec.dtype), K.shape)
    return (
        eye
        + sin_over_t[..., None] * K
        + one_minus_cos_over_t2[..., None] * _mm(K, K)
    )


def rotmat_to_rotvec(R: jnp.ndarray) -> jnp.ndarray:
    """SO(3) logarithm: rotation matrix `(..., 3, 3)` -> axis-angle vector `(..., 3)`."""
    trace = R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]
    cos_theta = jnp.clip((trace - 1.0) * 0.5, -1.0 + 1e-7, 1.0 - 1e-7)
    theta = jnp.arccos(cos_theta)

    vee = jnp.stack(
        [
            R[..., 2, 1] - R[..., 1, 2],
            R[..., 0, 2] - R[..., 2, 0],
            R[..., 1, 0] - R[..., 0, 1],
        ],
        axis=-1,
    )

    small = theta < 1e-3
    scale = jnp.where(
        small,
        0.5 + (theta * theta) / 12.0,
        theta / (2.0 * jnp.maximum(jnp.sin(theta), 1e-8)),
    )
    return vee * scale[..., None]


def _axis_angle_z_rotmat(angle: jnp.ndarray) -> jnp.ndarray:
    """Fast rotation matrix around local +Z axis for `(...,)` angles -> `(..., 3, 3)`."""
    c = jnp.cos(angle)
    s = jnp.sin(angle)
    zero = jnp.zeros_like(c)
    one = jnp.ones_like(c)
    return jnp.stack(
        [
            jnp.stack([c, -s, zero], axis=-1),
            jnp.stack([s, c, zero], axis=-1),
            jnp.stack([zero, zero, one], axis=-1),
        ],
        axis=-2,
    )


class DualTianjiArmIK:
    """Pure-JAX batched FK & DLS IK for both 7-DoF Tianji M6_CCS arms."""

    def __init__(self, metadata_path: str | pathlib.Path = "assets/scene_metadata.json") -> None:
        meta = json.loads(pathlib.Path(metadata_path).read_text(encoding="utf-8"))
        kin = meta["arm_kinematics"]
        sides = ("left", "right")

        base_pos = np.asarray([kin[s]["base_pos"] for s in sides], dtype=np.float32)  # (2, 3)
        base_quat = np.asarray([kin[s]["base_quat"] for s in sides], dtype=np.float32)  # (2, 4)
        base_rot = np.asarray(quat_wxyz_to_rotmat(jnp.asarray(base_quat)), dtype=np.float32)

        joint_pos = np.asarray([[j["body_pos"] for j in kin[s]["joints"]] for s in sides], dtype=np.float32)  # (2, 7, 3)
        joint_quat = np.asarray([[j["body_quat"] for j in kin[s]["joints"]] for s in sides], dtype=np.float32)
        joint_rot = np.asarray(quat_wxyz_to_rotmat(jnp.asarray(joint_quat)), dtype=np.float32)  # (2, 7, 3, 3)
        joint_axis = np.asarray([[j["axis"] for j in kin[s]["joints"]] for s in sides], dtype=np.float32)  # (2, 7, 3)

        ee_rel_pos = np.asarray([kin[s]["ee_rel_pos"] for s in sides], dtype=np.float32)  # (2, 3)
        ee_rel_quat = np.asarray([kin[s]["ee_rel_quat"] for s in sides], dtype=np.float32)
        ee_rel_rot = np.asarray(quat_wxyz_to_rotmat(jnp.asarray(ee_rel_quat)), dtype=np.float32)

        arm_limits = np.asarray(meta["arm_limits"], dtype=np.float32).reshape(2, 7, 2)
        q_arm_home = np.asarray(meta["q_arm_home"], dtype=np.float32).reshape(2, 7)

        whp = meta["wrist_home_poses"]
        home_pos = np.asarray([whp[s]["pos"] for s in sides], dtype=np.float32)  # (2, 3)
        home_rot = np.asarray([whp[s]["rotmat"] for s in sides], dtype=np.float32)  # (2, 3, 3)

        self.base_pos = base_pos
        self.base_rot = base_rot
        self.joint_pos = joint_pos
        self.joint_rot = joint_rot
        self.joint_axis = joint_axis
        self.ee_rel_pos = ee_rel_pos
        self.ee_rel_rot = ee_rel_rot
        self.arm_lo = arm_limits[..., 0]
        self.arm_hi = arm_limits[..., 1]
        self.q_arm_home = q_arm_home
        self.home_pos = home_pos
        self.home_rot = home_rot

        z_axis = np.asarray([0.0, 0.0, 1.0], dtype=np.float32)
        self._all_z_axes = bool(np.allclose(joint_axis, z_axis[None, None, :], atol=1e-6))

    def fk_and_jacobian(self, q_arm: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """Compute batched FK `(pos[B,2,3], rot[B,2,3,3], jac[B,2,6,7])`."""
        if q_arm.ndim == 2:
            q = q_arm.reshape((-1, 2, NUM_ARM_JOINTS_PER_SIDE))
        else:
            q = q_arm
        B = q.shape[0]

        p = jnp.broadcast_to(jnp.asarray(self.base_pos)[None], (B, 2, 3))
        R = jnp.broadcast_to(jnp.asarray(self.base_rot)[None], (B, 2, 3, 3))

        joint_origins = []
        joint_axes_w = []

        for i in range(NUM_ARM_JOINTS_PER_SIDE):
            b_pos = jnp.asarray(self.joint_pos[:, i, :])[None]  # (1, 2, 3)
            b_rot = jnp.asarray(self.joint_rot[:, i, :, :])[None]  # (1, 2, 3, 3)
            p = p + _mv(R, b_pos)
            R_pre = _mm(R, b_rot)

            if self._all_z_axes:
                axis_w = R_pre[..., :, 2]
                R_j = _axis_angle_z_rotmat(q[:, :, i])
            else:
                local_ax = jnp.asarray(self.joint_axis[:, i, :])[None]
                axis_w = _mv(R_pre, local_ax)
                R_j = rotvec_to_rotmat(local_ax * q[:, :, i][..., None])

            R = _mm(R_pre, R_j)
            joint_origins.append(p)
            joint_axes_w.append(axis_w)

        ee_pos_local = jnp.asarray(self.ee_rel_pos)[None]
        ee_rot_local = jnp.asarray(self.ee_rel_rot)[None]
        p_ee = p + _mv(R, ee_pos_local)
        R_ee = _mm(R, ee_rot_local)

        p_joints = jnp.stack(joint_origins, axis=-2)  # (B, 2, 7, 3)
        z_joints = jnp.stack(joint_axes_w, axis=-2)  # (B, 2, 7, 3)
        r_vec = p_ee[:, :, None, :] - p_joints
        j_pos = jnp.swapaxes(jnp.cross(z_joints, r_vec, axis=-1), -1, -2)  # (B, 2, 3, 7)
        j_rot = jnp.swapaxes(z_joints, -1, -2)  # (B, 2, 3, 7)
        jac = jnp.concatenate([j_pos, j_rot], axis=-2)  # (B, 2, 6, 7)
        return p_ee, R_ee, jac

    def forward_kinematics(self, q_arm: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
        pos, rot, _ = self.fk_and_jacobian(q_arm)
        return pos, rot

    def solve_ik_pose(
        self,
        q_arm: jnp.ndarray,
        target_pos: jnp.ndarray,
        target_rot: jnp.ndarray,
        *,
        damping: float = 0.04,
        nullspace_gain: float = 0.12,
        step_scale: float = 0.85,
        max_dq: float = 0.30,
        n_iters: int = 2,
    ) -> jnp.ndarray:
        """Batched DLS differential IK with nullspace posture regularization toward `q_arm_home`."""
        q = q_arm.reshape((-1, 2, NUM_ARM_JOINTS_PER_SIDE))
        lam2_eye = (damping * damping) * jnp.eye(6, dtype=q.dtype)
        q_home = jnp.asarray(self.q_arm_home)[None]
        lo = jnp.asarray(self.arm_lo)[None] + 0.02
        hi = jnp.asarray(self.arm_hi)[None] - 0.02

        for _ in range(n_iters):
            p_cur, R_cur, J = self.fk_and_jacobian(q)
            e_pos = target_pos - p_cur
            e_rot = rotmat_to_rotvec(_mm(target_rot, jnp.swapaxes(R_cur, -1, -2)))
            err = jnp.concatenate([e_pos, e_rot], axis=-1)  # (B, 2, 6)

            Jt = jnp.swapaxes(J, -1, -2)  # (B, 2, 7, 6)
            JJt = _mm(J, Jt) + lam2_eye  # (B, 2, 6, 6)
            v_null = nullspace_gain * (q_home - q)  # (B, 2, 7)
            Jv = _mm(J, v_null[..., None])  # (B, 2, 6, 1)

            rhs = jnp.concatenate([(step_scale * err)[..., None], Jv], axis=-1)  # (B, 2, 6, 2)
            sol = jnp.linalg.solve(JJt, rhs)  # (B, 2, 6, 2)
            Jt_sol = _mm(Jt, sol)  # (B, 2, 7, 2)

            dq_task = Jt_sol[..., 0]
            dq_null = v_null - Jt_sol[..., 1]
            dq = jnp.clip(dq_task + dq_null, -max_dq, max_dq)
            q = jnp.clip(q + dq, lo, hi)

        return q.reshape((-1, NUM_ARM_JOINTS))

    def solve_delta_ik(
        self,
        q_arm: jnp.ndarray,
        wrist_action: jnp.ndarray,
        *,
        pos_scale: tuple[float, float, float] = (0.14, 0.42, 0.14),
        rot_scale: tuple[float, float, float] = (0.45, 0.45, 0.45),
        damping: float = 0.04,
        nullspace_gain: float = 0.12,
        step_scale: float = 0.85,
        max_dq: float = 0.30,
        n_iters: int = 2,
    ) -> jnp.ndarray:
        """Map 12-D normalized wrist action `[-1, 1]` to 14-D Tianji arm joint targets."""
        wa = wrist_action.reshape((-1, 2, 6))
        p_scale = jnp.asarray(pos_scale, dtype=wa.dtype)[None, None, :]
        r_scale = jnp.asarray(rot_scale, dtype=wa.dtype)[None, None, :]

        target_pos = jnp.asarray(self.home_pos, dtype=wa.dtype)[None] + wa[..., :3] * p_scale
        delta_rot = rotvec_to_rotmat(wa[..., 3:] * r_scale)
        target_rot = _mm(delta_rot, jnp.asarray(self.home_rot, dtype=wa.dtype)[None])
        return self.solve_ik_pose(
            q_arm,
            target_pos,
            target_rot,
            damping=damping,
            nullspace_gain=nullspace_gain,
            step_scale=step_scale,
            max_dq=max_dq,
            n_iters=n_iters,
        )
