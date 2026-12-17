"""High-throughput 146-DoF MuJoCo Warp vectorized piano environment.

Runs `nworld = 2048` (configurable) parallel 146-DoF worlds (88 spring-loaded
piano keys + dual 7-DoF Tianji M6_CCS arms + dual 22-DoF Sharpa Wave hands)
on CUDA with zero-copy Warp <-> PyTorch tensors, batched GPU DLS arm IK,
50 Hz control (5 substeps @ dt=0.004 s), EMA action smoothing, exploration
noise, and exact Virtuoso reward & observation assembly.
"""

from __future__ import annotations

import json
import pathlib
from typing import Any

import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp

from virtuoso_sharpa.env.arm_ik import DualTianjiArmIK
from virtuoso_sharpa.spec import (
    ACTION_DIM,
    ACT_FINGERS,
    ACT_LEFT_FINGERS,
    ACT_RIGHT_FINGERS,
    ACT_WRISTS,
    FINGERTIP_SITE_NAMES,
    NUM_FINGER_JOINTS_PER_SIDE,
    NUM_KEYS,
    NUM_ROBOT_JOINTS,
    QPOS_KEYS,
    QPOS_LEFT_ARM,
    QPOS_LEFT_HAND,
    QPOS_RIGHT_ARM,
    QPOS_RIGHT_HAND,
    QPOS_ROBOT,
    TOTAL_DOFS,
    VirtuosoConfig,
    pack_obs,
    pack_state,
    unpack_state,
)


def _get_song_length(song: Any) -> int:
    for attr in ("num_steps", "length", "T"):
        if hasattr(song, attr):
            val = getattr(song, attr)
            if isinstance(val, int):
                return val
    return int(song.due_keys.shape[0])


class VirtuosoMJWarpEnv:
    """Vectorized 146-DoF MuJoCo Warp bimanual piano environment."""

    applies_ema_internally: bool = True

    def __init__(
        self,
        song: Any,
        cfg: VirtuosoConfig | None = None,
        device: str | torch.device | None = None,
        *,
        num_envs: int | None = None,
        xml_path: str | pathlib.Path | None = None,
        metadata_path: str | pathlib.Path | None = None,
        deterministic: bool = False,
        use_cuda_graph: bool = True,
    ) -> None:
        self.cfg = cfg if cfg is not None else VirtuosoConfig()
        dev_str = str(device) if device is not None else str(self.cfg.device)
        if dev_str == "cuda":
            dev_str = "cuda:0"
        self.device = torch.device(dev_str)
        self._wp_device = dev_str
        self.num_envs = int(num_envs if num_envs is not None else self.cfg.num_envs)
        self.nworld = self.num_envs
        self.deterministic = bool(deterministic)
        self.song = song
        self.song_len = _get_song_length(song)
        self.substeps = int(self.cfg.substeps)
        self.max_episode_steps = int(self.cfg.max_episode_steps)

        xml_p = pathlib.Path(xml_path if xml_path is not None else self.cfg.xml_path)
        meta_p = pathlib.Path(metadata_path if metadata_path is not None else self.cfg.metadata_path)
        self.xml_path = xml_p
        self.metadata_path = meta_p

        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        self.metadata = meta

        # Compile CPU MuJoCo model & verify exact 146 DoFs
        self.mj_model = mujoco.MjModel.from_xml_path(str(xml_p))
        assert self.mj_model.nq == TOTAL_DOFS, f"Expected nq={TOTAL_DOFS}, got {self.mj_model.nq}"
        assert self.mj_model.nv == TOTAL_DOFS, f"Expected nv={TOTAL_DOFS}, got {self.mj_model.nv}"
        assert self.mj_model.nu == NUM_ROBOT_JOINTS, f"Expected nu={NUM_ROBOT_JOINTS}, got {self.mj_model.nu}"

        # Canonical site indices for the 10 fingertips
        tip_ids = [
            mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_SITE, s)
            for s in FINGERTIP_SITE_NAMES
        ]
        assert all(i >= 0 for i in tip_ids), f"Missing fingertip sites: {FINGERTIP_SITE_NAMES}"
        self.tip_site_ids = torch.tensor(tip_ids, dtype=torch.long, device=self.device)

        # Allocate MuJoCo Warp model & data on target CUDA device
        # Constraints per world: 88 key limits + 44 finger frictionloss + contacts <= 320
        nconmax_per_world = 64
        njmax_per_world = 320
        with wp.ScopedDevice(self._wp_device):
            self.mjw_model = mjw.put_model(self.mj_model)
            if hasattr(self.mjw_model.opt, "warn_overflow") and hasattr(mjw, "OverflowType"):
                self.mjw_model.opt.warn_overflow &= ~int(mjw.OverflowType.LS_ITERATIONS)
            self.mjw_data = mjw.make_data(
                self.mj_model,
                nworld=self.num_envs,
                nconmax=nconmax_per_world,
                njmax=njmax_per_world,
            )

        # Zero-copy Warp -> PyTorch tensor views
        self.qpos_torch: torch.Tensor = wp.to_torch(self.mjw_data.qpos)  # [N, 146]
        self.qvel_torch: torch.Tensor = wp.to_torch(self.mjw_data.qvel)  # [N, 146]
        self.ctrl_torch: torch.Tensor = wp.to_torch(self.mjw_data.ctrl)  # [N, 58]
        self.site_xpos_torch: torch.Tensor = wp.to_torch(self.mjw_data.site_xpos)  # [N, nsite, 3]

        # Metadata buffers on GPU
        self.key_press_pos = torch.tensor(meta["key_press_pos"], dtype=torch.float32, device=self.device)
        self.key_is_black = torch.tensor(meta["key_is_black"], dtype=torch.bool, device=self.device)
        self.key_max_angle = torch.tensor(meta["key_max_angle"], dtype=torch.float32, device=self.device).clamp_min(1e-4)
        self.q_home = torch.tensor(meta["q_home"], dtype=torch.float32, device=self.device)
        self.ctrl_home = torch.tensor(meta["ctrl_home"], dtype=torch.float32, device=self.device)

        finger_lim = torch.tensor(meta["finger_limits"], dtype=torch.float32, device=self.device)  # [44, 2]
        self.finger_lo = finger_lim[:, 0]
        self.finger_hi = finger_lim[:, 1]
        self.q_finger_home = torch.tensor(meta["q_finger_home"], dtype=torch.float32, device=self.device)
        self.finger_pos_span = (self.finger_hi - self.q_finger_home).clamp_min(1e-4)
        self.finger_neg_span = (self.q_finger_home - self.finger_lo).clamp_min(1e-4)

        # Exploration noise scale [56]
        noise_scale = torch.empty((ACTION_DIM,), dtype=torch.float32, device=self.device)
        noise_scale[ACT_FINGERS] = float(self.cfg.noise_finger)
        noise_scale[ACT_WRISTS] = float(self.cfg.noise_palm)
        self._noise_scale = noise_scale

        # Batched GPU DLS Arm IK
        self.ik = DualTianjiArmIK(metadata_path=meta_p, device=self.device)

        # Episode tracking buffers
        self.song_step = torch.zeros((self.num_envs,), dtype=torch.long, device=self.device)
        self.ep_step = torch.zeros((self.num_envs,), dtype=torch.long, device=self.device)
        self.prev_action = torch.zeros((self.num_envs, ACTION_DIM), dtype=torch.float32, device=self.device)
        self.was_pressed = torch.zeros((self.num_envs, NUM_KEYS), dtype=torch.bool, device=self.device)

        # Optional CUDA graph for the 5 MJWarp physics substeps
        self._step_graph = None
        self._use_cuda_graph = bool(use_cuda_graph and self.device.type == "cuda")

        # Initialize state to home keyframe
        self._init_physics_state()
        if self._use_cuda_graph:
            self._capture_step_graph()

    def _init_physics_state(self) -> None:
        self.qpos_torch.copy_(self.q_home.unsqueeze(0))
        self.qvel_torch.zero_()
        self.ctrl_torch.copy_(self.ctrl_home.unsqueeze(0))
        with wp.ScopedDevice(self._wp_device):
            mjw.forward(self.mjw_model, self.mjw_data)
            wp.synchronize()

    def _capture_step_graph(self) -> None:
        """Warm up and capture the multi-substep `mjw.step` sequence into a CUDA graph."""
        try:
            with wp.ScopedDevice(self._wp_device):
                # Warm up kernels before capture
                mjw.step(self.mjw_model, self.mjw_data)
                wp.synchronize()
                # Reset back to home before capture
                self.qpos_torch.copy_(self.q_home.unsqueeze(0))
                self.qvel_torch.zero_()
                self.ctrl_torch.copy_(self.ctrl_home.unsqueeze(0))
                mjw.forward(self.mjw_model, self.mjw_data)
                wp.synchronize()

                with wp.ScopedCapture() as capture:
                    for _ in range(self.substeps):
                        mjw.step(self.mjw_model, self.mjw_data)
                self._step_graph = capture.graph

                # Restore clean home state after warmup/capture
                self.qpos_torch.copy_(self.q_home.unsqueeze(0))
                self.qvel_torch.zero_()
                self.ctrl_torch.copy_(self.ctrl_home.unsqueeze(0))
                mjw.forward(self.mjw_model, self.mjw_data)
                wp.synchronize()
        except Exception:
            self._step_graph = None

    def get_qpos(self) -> torch.Tensor:
        """Return `[N, 146]` full MuJoCo generalized positions."""
        return self.qpos_torch

    def get_state(self) -> torch.Tensor:
        """Extract flat state `[N, 322] = (q_robot[58], dq_robot[58], x_tip[30], p_key[88], v_key[88])`."""
        q_robot = self.qpos_torch[:, QPOS_ROBOT]
        dq_robot = self.qvel_torch[:, QPOS_ROBOT]
        x_tip = self.site_xpos_torch[:, self.tip_site_ids, :].reshape(self.num_envs, -1)
        p_key = (self.qpos_torch[:, QPOS_KEYS] / self.key_max_angle.unsqueeze(0)).clamp(0.0, 1.0)
        v_key = self.qvel_torch[:, QPOS_KEYS]
        return pack_state(q_robot, dq_robot, x_tip, p_key, v_key)

    def get_obs(self, state: torch.Tensor | None = None) -> torch.Tensor:
        """Assemble policy/critic observation `[N, 1754]`."""
        if state is None:
            state = self.get_state()
        step_clamped = self.song_step.clamp(0, max(0, self.song_len - 1))
        future_keys, future_tips = self.song.get_lookahead(step_clamped)
        return pack_obs(state, self.prev_action, future_keys, future_tips)

    def _map_action_to_ctrl(self, applied_action: torch.Tensor) -> torch.Tensor:
        """Convert normalized 56-D action `[-1, 1]` to 58-D MuJoCo actuator targets `ctrl`."""
        # 1. Fingers [0:44]: piecewise linear around q_finger_home covering full [lo, hi]
        a_f = applied_action[:, ACT_FINGERS]
        q_f_tgt = (
            self.q_finger_home.unsqueeze(0)
            + a_f.clamp_min(0.0) * self.finger_pos_span.unsqueeze(0)
            + a_f.clamp_max(0.0) * self.finger_neg_span.unsqueeze(0)
        )

        # 2. Wrists [44:56]: batched GPU DLS IK -> 14-D Tianji arm joint targets
        q_arm_cur = torch.cat(
            [self.qpos_torch[:, QPOS_LEFT_ARM], self.qpos_torch[:, QPOS_RIGHT_ARM]], dim=-1
        )
        q_arm_tgt = self.ik.solve_delta_ik(
            q_arm_cur,
            applied_action[:, ACT_WRISTS],
            pos_scale=self.cfg.wrist_pos_scale,
            rot_scale=self.cfg.wrist_rot_scale,
            n_iters=2,
        )

        # Pack into ctrl order: [L_arm(7), L_hand(22), R_arm(7), R_hand(22)]
        ctrl = torch.empty((self.num_envs, NUM_ROBOT_JOINTS), dtype=torch.float32, device=self.device)
        ctrl[:, 0:7] = q_arm_tgt[:, 0:7]
        ctrl[:, 7:29] = q_f_tgt[:, ACT_LEFT_FINGERS]
        ctrl[:, 29:36] = q_arm_tgt[:, 7:14]
        ctrl[:, 36:58] = q_f_tgt[:, ACT_RIGHT_FINGERS]
        return ctrl

    def _reset_indices(
        self,
        env_ids: torch.Tensor,
        song_start_steps: torch.Tensor | None = None,
        deterministic: bool | None = None,
        eval_mode: bool = False,
    ) -> None:
        if env_ids.numel() == 0:
            return
        env_ids = env_ids.to(device=self.device, dtype=torch.long)
        is_det = self.deterministic if deterministic is None else bool(deterministic)
        if eval_mode:
            is_det = True

        self.qpos_torch[env_ids] = self.q_home.unsqueeze(0)
        self.qvel_torch[env_ids] = 0.0
        self.ctrl_torch[env_ids] = self.ctrl_home.unsqueeze(0)

        # Zero warmstart/acceleration buffers cleanly when resetting full batch
        if env_ids.numel() == self.num_envs:
            with wp.ScopedDevice(self._wp_device):
                mjw.forward(self.mjw_model, self.mjw_data)
        else:
            with wp.ScopedDevice(self._wp_device):
                mjw.kinematics(self.mjw_model, self.mjw_data)

        self.prev_action[env_ids] = 0.0
        self.ep_step[env_ids] = 0
        self.was_pressed[env_ids] = False

        if song_start_steps is not None:
            self.song_step[env_ids] = song_start_steps.to(device=self.device, dtype=torch.long)
        elif is_det:
            self.song_step[env_ids] = 0
        else:
            max_start = max(1, self.song_len - 32)
            self.song_step[env_ids] = torch.randint(
                0, max_start, (env_ids.numel(),), device=self.device, dtype=torch.long
            )

    @torch.no_grad()
    def reset(
        self,
        env_ids: torch.Tensor | None = None,
        song_start_steps: torch.Tensor | None = None,
        *,
        deterministic: bool | None = None,
        eval_mode: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Reset specified (or all) environments and return `(state[N, 322], obs[N, 1754])`."""
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device, dtype=torch.long)
        self._reset_indices(
            env_ids,
            song_start_steps=song_start_steps,
            deterministic=deterministic,
            eval_mode=eval_mode,
        )
        state = self.get_state()
        obs = self.get_obs(state)
        return state, obs

    @torch.no_grad()
    def step(
        self,
        action: torch.Tensor,
        *,
        add_noise: bool | None = None,
        apply_ema: bool = True,
        deterministic: bool | None = None,
        auto_reset: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        """Advance all environments by one 50 Hz control step (5 physics substeps).

        Returns:
            state: `[N, 322]` post-step (or post-reset if done) state.
            obs: `[N, 1754]` observation.
            reward: `[N]` total Virtuoso reward for this transition.
            done: `[N]` bool termination mask.
            info: dict containing `applied_action`, `terminal_p_key`, `reward_components`, etc.
        """
        from virtuoso_sharpa.rl.rewards import compute_virtuoso_reward, update_was_pressed

        raw_action = action.to(device=self.device, dtype=torch.float32).clamp(-1.0, 1.0)
        prev_action_before = self.prev_action.clone()

        if apply_ema:
            alpha = float(self.cfg.action_ema)
            applied_action = alpha * raw_action + (1.0 - alpha) * prev_action_before
        else:
            applied_action = raw_action

        if add_noise is not None:
            use_noise = bool(add_noise)
        elif deterministic is not None:
            use_noise = not bool(deterministic)
        else:
            use_noise = not self.deterministic

        if use_noise:
            applied_action = applied_action + torch.randn_like(applied_action) * self._noise_scale
        applied_action = applied_action.clamp(-1.0, 1.0)

        # Compute 58-D actuator controls and write zero-copy into MJWarp
        ctrl = self._map_action_to_ctrl(applied_action)
        self.ctrl_torch.copy_(ctrl)

        # Step physics 5 substeps (dt = 0.004 -> 0.02 s = 50 Hz)
        with wp.ScopedDevice(self._wp_device):
            if self._step_graph is not None:
                wp.capture_launch(self._step_graph)
            else:
                for _ in range(self.substeps):
                    mjw.step(self.mjw_model, self.mjw_data)

        # Extract post-step physical state (before any auto-reset)
        post_state = self.get_state()
        u_post = unpack_state(post_state)

        # Compute exact Virtuoso reward for current song_step
        cur_step = self.song_step.clamp(0, max(0, self.song_len - 1))
        step_targets = self.song.get_step_targets(cur_step)
        reward, rew_components = compute_virtuoso_reward(
            p_key=u_post.p_key,
            v_key=u_post.v_key,
            x_tip=u_post.x_tip,
            action=applied_action,
            prev_action=prev_action_before,
            step_targets=step_targets,
            was_pressed_mask=self.was_pressed,
        )

        # Update mid-note pressed mask and step counters
        self.was_pressed = update_was_pressed(
            self.was_pressed,
            u_post.p_key,
            step_targets["note_onset"],
            threshold=self.cfg.key_press_threshold,
        )
        self.prev_action.copy_(applied_action)
        self.ep_step += 1
        self.song_step += 1

        # Guard against rare numerical instability
        nonfinite = ~torch.isfinite(post_state).all(dim=-1)
        done = (self.ep_step >= self.max_episode_steps) | (self.song_step >= self.song_len) | nonfinite

        info: dict[str, Any] = {
            "applied_action": applied_action,
            "terminal_p_key": u_post.p_key.clone(),
            "terminal_state": post_state.clone(),
            "reward_components": {k: v.detach() for k, v in rew_components.items()},
            "nonfinite_count": int(nonfinite.sum().item()),
        }

        if auto_reset and done.any():
            done_ids = torch.nonzero(done, as_tuple=False).squeeze(-1)
            self._reset_indices(done_ids, deterministic=deterministic)
            state = self.get_state()
        else:
            state = post_state

        obs = self.get_obs(state)
        return state, obs, reward, done, info

    @torch.no_grad()
    def evaluate_policy(self, policy: Any) -> dict[str, float]:
        """Run deterministic full-song evaluation from `t = 0` and compute Note F1."""
        from virtuoso_sharpa.music.song import compute_note_f1

        was_training = getattr(policy, "training", False)
        if hasattr(policy, "eval"):
            policy.eval()

        # Reset all worlds deterministically to song_step=0
        state, obs = self.reset(deterministic=True, eval_mode=True)
        T = self.song_len
        p_key_traj = torch.zeros((T, NUM_KEYS), dtype=torch.float32, device=self.device)
        total_reward = 0.0

        for t in range(T):
            raw_action = policy(obs)
            state, obs, reward, done, info = self.step(
                raw_action,
                add_noise=False,
                apply_ema=True,
                deterministic=True,
                auto_reset=False,
            )
            p_key_traj[t] = info["terminal_p_key"][0]
            total_reward += float(reward[0].item())

        if was_training and hasattr(policy, "train"):
            policy.train()

        # Re-reset cleanly so subsequent training starts from valid randomized states
        self.reset()

        f1_dict = compute_note_f1(
            p_key_traj,
            self.song.due_keys[:T].to(self.device),
            threshold=self.cfg.key_press_threshold,
        )
        return {
            "eval_f1": float(f1_dict["f1"]),
            "eval_precision": float(f1_dict["precision"]),
            "eval_recall": float(f1_dict["recall"]),
            "eval_onset_f1": float(f1_dict.get("onset_f1", 0.0)),
            "eval_reward": total_reward,
            "eval_mean_reward": total_reward / max(1, T),
            "eval_max_p_key": float(p_key_traj.max().item()),
        }
