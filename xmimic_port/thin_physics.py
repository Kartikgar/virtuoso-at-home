"""XMimic-style Thin MuJoCo Warp physics bridge for the 146-DoF Virtuoso-Sharpa piano scene.

Wraps `assets/virtuoso_146dof.xml` in a single `wp.jax_callable` with `WARP_STAGED`
CUDA graph capture: one XLA custom call per 50 Hz control step runs all 5 physics
substeps (dt=0.004 s) and gathers the 10 fingertip site world positions (`[N, 30]`)
directly on GPU without leaving the XLA program or touching the host.
"""

from __future__ import annotations

import json
import pathlib
from typing import Any

import jax
import jax.numpy as jnp
import mujoco
import mujoco_warp as mjw
import numpy as np
import warp as wp

from .arm_ik import DualTianjiArmIK
from .config import (
    ACT_FINGERS,
    ACT_LEFT_FINGERS,
    ACT_RIGHT_FINGERS,
    ACT_WRISTS,
    FINGERTIP_SITE_NAMES,
    NUM_FINGERTIPS,
    NUM_KEYS,
    NUM_ROBOT_JOINTS,
    PHYSICS_SUBSTEPS,
    QPOS_KEYS,
    QPOS_LEFT_ARM,
    QPOS_RIGHT_ARM,
    QPOS_ROBOT,
    TIP_POS_DIM,
    TOTAL_DOFS,
)

GRAPH_MODES = {
    "staged": "WARP_STAGED",
    "staged_ex": "WARP_STAGED_EX",
    "warp": "WARP",
}


@wp.kernel(enable_backward=False)
def _gather_fingertips(
    site_xpos: wp.array2d(dtype=wp.vec3),
    tip_ids: wp.array(dtype=int),
    tips_out: wp.array2d(dtype=float),
):
    worldid, tip_idx = wp.tid()
    sid = tip_ids[tip_idx]
    pos = site_xpos[worldid, sid]
    base = tip_idx * 3
    tips_out[worldid, base + 0] = pos[0]
    tips_out[worldid, base + 1] = pos[1]
    tips_out[worldid, base + 2] = pos[2]


class ThinPianoPhysics:
    """Direct MuJoCo Warp -> JAX `wp.jax_callable` for N parallel 146-DoF piano worlds."""

    def __init__(
        self,
        xml_path: str | pathlib.Path = "assets/virtuoso_146dof.xml",
        metadata_path: str | pathlib.Path = "assets/scene_metadata.json",
        num_envs: int = 2048,
        substeps: int = PHYSICS_SUBSTEPS,
        nconmax: int = 64,
        njmax: int = 320,
        graph_mode: str = "staged",
        jax_device: Any = None,
    ) -> None:
        assert graph_mode in GRAPH_MODES, f"graph_mode must be one of {tuple(GRAPH_MODES)}"
        self.xml_path = pathlib.Path(xml_path)
        self.metadata_path = pathlib.Path(metadata_path)
        self.num_envs = int(num_envs)
        self.substeps = int(substeps)
        self.meta = json.loads(self.metadata_path.read_text(encoding="utf-8"))

        # Load CPU MuJoCo model & verify exact 146-DoF parity
        self.mj_model = mujoco.MjModel.from_xml_path(str(self.xml_path))
        assert self.mj_model.nq == TOTAL_DOFS, f"Expected nq={TOTAL_DOFS}, got {self.mj_model.nq}"
        assert self.mj_model.nv == TOTAL_DOFS, f"Expected nv={TOTAL_DOFS}, got {self.mj_model.nv}"
        assert self.mj_model.nu == NUM_ROBOT_JOINTS, f"Expected nu={NUM_ROBOT_JOINTS}, got {self.mj_model.nu}"

        tip_ids = [
            mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_SITE, s)
            for s in FINGERTIP_SITE_NAMES
        ]
        assert all(i >= 0 for i in tip_ids), f"Missing fingertip sites: {FINGERTIP_SITE_NAMES}"
        self.tip_site_ids_np = np.asarray(tip_ids, dtype=np.int32)

        # Precompute exact fingertip world positions at home keyframe using CPU MuJoCo
        mj_data = mujoco.MjData(self.mj_model)
        self.q_home_np = np.asarray(self.meta["q_home"], dtype=np.float32)
        self.ctrl_home_np = np.asarray(self.meta["ctrl_home"], dtype=np.float32)
        mj_data.qpos[:] = self.q_home_np
        mj_data.qvel[:] = 0.0
        mj_data.ctrl[:] = self.ctrl_home_np
        mujoco.mj_forward(self.mj_model, mj_data)
        self.x_tip_home_np = mj_data.site_xpos[self.tip_site_ids_np].reshape(TIP_POS_DIM).astype(np.float32)

        # Metadata constants for JAX env computations
        self.key_press_pos_np = np.asarray(self.meta["key_press_pos"], dtype=np.float32)  # (88, 3)
        self.key_is_black_np = np.asarray(self.meta["key_is_black"], dtype=np.float32)  # (88,)
        self.key_max_angle_np = np.maximum(np.asarray(self.meta["key_max_angle"], dtype=np.float32), 1e-4)

        finger_lim = np.asarray(self.meta["finger_limits"], dtype=np.float32)  # (44, 2)
        self.q_finger_home_np = np.asarray(self.meta["q_finger_home"], dtype=np.float32)
        self.finger_pos_span_np = np.maximum(finger_lim[:, 1] - self.q_finger_home_np, 1e-4)
        self.finger_neg_span_np = np.maximum(self.q_finger_home_np - finger_lim[:, 0], 1e-4)

        self.ik = DualTianjiArmIK(self.metadata_path)

        # Allocate persistent Warp model & data on JAX's CUDA device
        wp.init()
        dev = jax_device if jax_device is not None else jax.devices()[0]
        self.wp_device = wp.get_device(f"cuda:{dev.id}")
        with wp.ScopedDevice(self.wp_device):
            m = mjw.put_model(self.mj_model)
            if hasattr(m.opt, "warn_overflow") and hasattr(mjw, "OverflowType"):
                m.opt.warn_overflow &= ~int(mjw.OverflowType.LS_ITERATIONS)
            d = mjw.make_data(
                self.mj_model,
                nworld=self.num_envs,
                nconmax=int(nconmax),
                njmax=int(njmax),
            )
            tip_ids_wp = wp.array(self.tip_site_ids_np, dtype=int, device=self.wp_device)
            # Warm up all MuJoCo Warp kernels before CUDA graph capture
            q_init_wp = wp.array(
                np.broadcast_to(self.q_home_np[None, :], (self.num_envs, TOTAL_DOFS)).copy(),
                dtype=float,
                device=self.wp_device,
            )
            ctrl_init_wp = wp.array(
                np.broadcast_to(self.ctrl_home_np[None, :], (self.num_envs, NUM_ROBOT_JOINTS)).copy(),
                dtype=float,
                device=self.wp_device,
            )
            wp.copy(d.qpos, q_init_wp)
            d.qvel.zero_()
            wp.copy(d.ctrl, ctrl_init_wp)
            mjw.step(m, d)
            wp.synchronize_device(self.wp_device)

        self.m = m
        self.d = d
        self._tip_ids_wp = tip_ids_wp
        n_worlds = self.num_envs
        n_substeps = self.substeps

        def control_step(
            qpos: wp.array2d(dtype=float),
            qvel: wp.array2d(dtype=float),
            warm: wp.array2d(dtype=float),
            ctrl: wp.array2d(dtype=float),
            qpos_o: wp.array2d(dtype=float),
            qvel_o: wp.array2d(dtype=float),
            warm_o: wp.array2d(dtype=float),
            x_tip_o: wp.array2d(dtype=float),
        ):
            wp.copy(d.qpos, qpos)
            wp.copy(d.qvel, qvel)
            wp.copy(d.qacc_warmstart, warm)
            wp.copy(d.ctrl, ctrl)
            for _ in range(n_substeps):
                mjw.step(m, d)
            wp.copy(qpos_o, d.qpos)
            wp.copy(qvel_o, d.qvel)
            wp.copy(warm_o, d.qacc_warmstart)
            wp.launch(
                _gather_fingertips,
                dim=(n_worlds, NUM_FINGERTIPS),
                inputs=[d.site_xpos, tip_ids_wp],
                outputs=[x_tip_o],
            )

        staged = graph_mode != "warp"
        kw = {"stage_in_argnames": ("qpos", "qvel", "warm", "ctrl")} if staged else {}
        self.call = wp.jax_callable(
            control_step,
            num_outputs=4,
            graph_mode=getattr(wp.JaxCallableGraphMode, GRAPH_MODES[graph_mode]),
            vmap_method=None,
            output_dims={
                "qpos_o": (n_worlds, TOTAL_DOFS),
                "qvel_o": (n_worlds, TOTAL_DOFS),
                "warm_o": (n_worlds, TOTAL_DOFS),
                "x_tip_o": (n_worlds, TIP_POS_DIM),
            },
            **kw,
        )

    def action_to_ctrl(
        self,
        qpos: jnp.ndarray,
        applied_action: jnp.ndarray,
        wrist_pos_scale: tuple[float, float, float] = (0.14, 0.42, 0.14),
        wrist_rot_scale: tuple[float, float, float] = (0.45, 0.45, 0.45),
    ) -> jnp.ndarray:
        """Convert normalized 56-D action `[-1, 1]` to 58-D MuJoCo actuator targets `ctrl`."""
        a_f = applied_action[:, ACT_FINGERS]
        q_f_home = jnp.asarray(self.q_finger_home_np)[None]
        pos_span = jnp.asarray(self.finger_pos_span_np)[None]
        neg_span = jnp.asarray(self.finger_neg_span_np)[None]
        q_f_tgt = q_f_home + jnp.maximum(a_f, 0.0) * pos_span + jnp.minimum(a_f, 0.0) * neg_span

        q_arm_cur = jnp.concatenate([qpos[:, QPOS_LEFT_ARM], qpos[:, QPOS_RIGHT_ARM]], axis=-1)
        q_arm_tgt = self.ik.solve_delta_ik(
            q_arm_cur,
            applied_action[:, ACT_WRISTS],
            pos_scale=wrist_pos_scale,
            rot_scale=wrist_rot_scale,
            n_iters=2,
        )
        return jnp.concatenate(
            [
                q_arm_tgt[:, 0:7],
                q_f_tgt[:, ACT_LEFT_FINGERS],
                q_arm_tgt[:, 7:14],
                q_f_tgt[:, ACT_RIGHT_FINGERS],
            ],
            axis=-1,
        )

    def extract_state(
        self,
        qpos: jnp.ndarray,
        qvel: jnp.ndarray,
        x_tip: jnp.ndarray,
    ) -> jnp.ndarray:
        """Pack `[N, 322] = (q_robot[58], dq_robot[58], x_tip[30], p_key[88], v_key[88])`."""
        q_robot = qpos[:, QPOS_ROBOT]
        dq_robot = qvel[:, QPOS_ROBOT]
        p_key = jnp.clip(qpos[:, QPOS_KEYS] / jnp.asarray(self.key_max_angle_np)[None], 0.0, 1.0)
        v_key = qvel[:, QPOS_KEYS]
        return jnp.concatenate([q_robot, dq_robot, x_tip, p_key, v_key], axis=-1)

    def step(
        self,
        qpos: jnp.ndarray,
        qvel: jnp.ndarray,
        warm: jnp.ndarray,
        applied_action: jnp.ndarray,
        wrist_pos_scale: tuple[float, float, float] = (0.14, 0.42, 0.14),
        wrist_rot_scale: tuple[float, float, float] = (0.45, 0.45, 0.45),
    ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """Run one 50 Hz control step (5 substeps) inside XLA and return `(qpos, qvel, warm, x_tip)`."""
        ctrl = self.action_to_ctrl(qpos, applied_action, wrist_pos_scale, wrist_rot_scale)
        return self.call(qpos, qvel, warm, ctrl)
