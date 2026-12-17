"""Virtuoso / SuperMimic Differentiable World-Model BPTT Trainer.

Implements the exact Virtuoso training loop:
  1. Warm-up: collect diverse contact-inducing rollouts in MJWarp + run `wm_warmup`
     world-model gradient updates (`K=10`).
  2. Main loop:
     a) Collect `rollout_steps` (16) steps across `num_envs` (2,048) MJWarp worlds
        with EMA `0.5` & exploration noise (`0.05` fingers / `0.01` palms) -> push to
        GPU replay buffer & update running normalizers.
     b) Update World Model: `wm_updates` (4) AdamW steps (`batch=1536`, `K=10`,
        `lr=2e-4`, grad clip `1.0`).
     c) Freeze WM -> sample `policy_batch` (2,048) starts -> `H=32` imagined rollout
        with policy (EMA `0.5`) & differentiable Virtuoso rewards + `gamma^H * V(s_H)`
        -> direct BPTT update (`Adam`, `lr=2e-4`, `beta2=0.95`, per-elem clip `0.1`,
        norm clip `1.0`).
     d) Compute detached TD(`lambda=0.95`) returns -> update Critic with Huber loss
        (`Adam`, `lr=2e-4`, norm clip `1.0`).
     e) Periodic deterministic full-song real-sim evaluation -> Note Precision/Recall/F1,
        logging to `logs/metrics.jsonl`, saving `checkpoints/best.pt` & `latest.pt`,
        and early stopping when Note F1 >= `target_f1` (0.85).
"""

from __future__ import annotations

import copy
import dataclasses
import inspect
import json
import math
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from virtuoso_sharpa.rl.policy import VirtuosoCritic, VirtuosoPolicy
from virtuoso_sharpa.rl.replay_buffer import GPUReplayBuffer
from virtuoso_sharpa.rl.world_model import VirtuosoWorldModel
from virtuoso_sharpa.spec import (
    ACTION_DIM,
    ACT_FINGERS,
    ACT_LEFT_WRIST,
    ACT_RIGHT_WRIST,
    ACT_WRISTS,
    NUM_FINGERTIPS,
    NUM_KEYS,
    OBS_DIM,
    VirtuosoConfig,
    pack_obs,
    unpack_state,
)


def _has_finite_grads(parameters: Any) -> bool:
    for p in parameters:
        if p.grad is not None and not torch.isfinite(p.grad).all():
            return False
    return True


def _get_song_length(song: Any) -> int:
    for attr in ("num_steps", "length", "T"):
        if hasattr(song, attr):
            val = getattr(song, attr)
            if isinstance(val, int):
                return val
    return int(song.due_keys.shape[0])


def compute_td_lambda_returns(
    rewards: torch.Tensor,
    values: torch.Tensor,
    gamma: float = 0.98,
    lam: float = 0.95,
) -> torch.Tensor:
    """Compute exact TD(lambda) targets `G_t` for `t = 0 .. H-1`.

    Args:
        rewards: `[H, B]` detached imagined rewards.
        values: `[H+1, B]` detached critic value predictions for `s_0 .. s_H`.
        gamma: Discount factor (0.98).
        lam: GAE/TD lambda (0.95).

    Returns:
        returns: `[H, B]` TD(lambda) return targets.
    """
    H, B = rewards.shape
    returns = torch.empty((H, B), dtype=rewards.dtype, device=rewards.device)
    g = values[H]
    one_minus_lam = 1.0 - lam
    for h in range(H - 1, -1, -1):
        g = rewards[h] + gamma * (one_minus_lam * values[h + 1] + lam * g)
        returns[h] = g
    return returns


class VirtuosoTrainer:
    """End-to-end Virtuoso differentiable world-model RL trainer."""

    def __init__(
        self,
        env: Any,
        song: Any,
        key_press_pos: torch.Tensor,
        key_is_black: torch.Tensor,
        cfg: VirtuosoConfig | None = None,
        eval_env: Any | None = None,
        checkpoint_dir: str | Path = "checkpoints",
        log_dir: str | Path = "logs",
        use_bf16: bool = True,
        compile_models: bool = False,
        warmup_collect_steps: int = 48,
        critic_minibatches: int = 4,
        critic_huber_delta: float = 1.0,
        tip_track_weight: float | None = None,
        tip_track_end: float | None = None,
        tip_track_anneal_iters: int = 250,
        wrong_key_weight: float | None = None,
        missed_key_weight: float | None = None,
        xy_tip_weight: float = 0.0,
        policy_ema_decay: float = 0.0,
        endpoint_start_frac: float = 0.0,
        explore_cohort: float = 0.0,
        active_key_boost: float = 0.0,
    ) -> None:
        self.cfg = cfg if cfg is not None else VirtuosoConfig()
        self.device = torch.device(self.cfg.device)
        self.env = env
        self.eval_env = eval_env
        self.song = song
        self.song_len = _get_song_length(song)

        self.checkpoint_dir = Path(checkpoint_dir)
        self.log_dir = Path(log_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path = self.log_dir / "metrics.jsonl"

        self.warmup_collect_steps = int(warmup_collect_steps)
        self.critic_minibatches = max(1, int(critic_minibatches))
        self.critic_huber_delta = float(critic_huber_delta)
        self.tip_track_weight = tip_track_weight
        self.tip_track_end = tip_track_end
        self.tip_track_anneal_iters = max(1, int(tip_track_anneal_iters))
        self.wrong_key_weight = wrong_key_weight
        self.missed_key_weight = missed_key_weight
        self.xy_tip_weight = float(xy_tip_weight)
        self.policy_ema_decay = float(policy_ema_decay)
        self.endpoint_start_frac = float(endpoint_start_frac)
        self.explore_cohort = float(explore_cohort)
        self.active_key_boost = float(active_key_boost)

        # Infer actual num_envs from env if present
        num_envs = int(getattr(env, "num_envs", getattr(env, "nworld", self.cfg.num_envs)))
        self.num_envs = num_envs

        # Replay buffer on GPU
        self.replay_buffer = GPUReplayBuffer(
            buffer_steps=self.cfg.buffer_steps,
            num_envs=self.num_envs,
            device=self.device,
        )

        # Models
        self.world_model = VirtuosoWorldModel(
            key_press_pos=key_press_pos.to(self.device),
            key_is_black=key_is_black.to(self.device),
            cfg=self.cfg,
            use_bf16=use_bf16,
        ).to(self.device)
        self.policy = VirtuosoPolicy(use_bf16=use_bf16).to(self.device)
        self.critic = VirtuosoCritic(use_bf16=use_bf16).to(self.device)
        self.policy_ema: VirtuosoPolicy | None = (
            copy.deepcopy(self.policy).to(self.device) if self.policy_ema_decay > 0.0 else None
        )
        if self.policy_ema is not None:
            for p in self.policy_ema.parameters():
                p.requires_grad_(False)

        if compile_models and hasattr(torch, "compile"):
            self.world_model.robot_net.mlp = torch.compile(self.world_model.robot_net.mlp)
            self.world_model.key_net.mlp = torch.compile(self.world_model.key_net.mlp)
            self.policy.mlp = torch.compile(self.policy.mlp)
            self.critic.mlp = torch.compile(self.critic.mlp)

        # Optimizers (exact Virtuoso settings)
        self.wm_opt = torch.optim.AdamW(
            self.world_model.parameters(),
            lr=self.cfg.wm_lr,
            weight_decay=self.cfg.wm_weight_decay,
        )
        self.policy_opt = torch.optim.Adam(
            self.policy.parameters(),
            lr=self.cfg.policy_lr,
            betas=(0.9, self.cfg.policy_beta2),
        )
        self.critic_opt = torch.optim.Adam(
            self.critic.parameters(),
            lr=self.cfg.critic_lr,
        )

        # Inspect env.step signature once so we pass flags cleanly without double EMA/noise
        self._env_step_params = set(inspect.signature(self.env.step).parameters.keys())

        # Persistent rollout tracking buffers across iterations
        self._curr_state: torch.Tensor | None = None
        self._curr_obs: torch.Tensor | None = None
        self._curr_prev_action = torch.zeros((self.num_envs, ACTION_DIM), dtype=torch.float32, device=self.device)
        self._curr_song_step = torch.zeros((self.num_envs,), dtype=torch.long, device=self.device)
        self._curr_was_pressed = torch.zeros((self.num_envs, NUM_KEYS), dtype=torch.bool, device=self.device)
        self._env_initialized = False

        # Noise scale vector [56]: 0.05 fingers [0:44], 0.01 palms [44:56]
        noise_scale = torch.empty((ACTION_DIM,), dtype=torch.float32, device=self.device)
        noise_scale[ACT_FINGERS] = self.cfg.noise_finger
        noise_scale[ACT_WRISTS] = self.cfg.noise_palm
        self._noise_scale = noise_scale

        # Training state
        self.iteration: int = 0
        self.total_env_steps: int = 0
        self.best_f1: float = -1.0
        self.start_time: float = time.perf_counter()

    # ------------------------------------------------------------------
    # Observation & env interaction helpers
    # ------------------------------------------------------------------

    def build_obs(
        self,
        state: torch.Tensor,
        prev_action: torch.Tensor,
        song_step: torch.Tensor,
    ) -> torch.Tensor:
        """Assemble policy/critic observation `[B, 1754]`."""
        future_keys, future_tips = self.song.get_lookahead(song_step)
        return pack_obs(state, prev_action, future_keys, future_tips)

    def _read_env_song_step(self) -> torch.Tensor:
        for attr in ("song_step", "song_steps", "step_idx", "song_t"):
            val = getattr(self.env, attr, None)
            if isinstance(val, torch.Tensor):
                return val.to(device=self.device, dtype=torch.long).clone()
        return self._curr_song_step.clone()

    def _read_env_prev_action(self) -> torch.Tensor:
        for attr in ("prev_action", "last_action", "smoothed_action"):
            val = getattr(self.env, attr, None)
            if isinstance(val, torch.Tensor):
                return val.to(device=self.device, dtype=torch.float32).clone()
        return self._curr_prev_action.clone()

    def _ensure_env_reset(self) -> None:
        if self._env_initialized:
            return
        res = self.env.reset()
        if isinstance(res, tuple):
            state, obs = res[0], res[1]
        else:
            state = res
            obs = None
        self._curr_state = state.to(self.device)
        self._curr_prev_action = self._read_env_prev_action()
        self._curr_song_step = self._read_env_song_step()
        self._curr_was_pressed.zero_()
        self._curr_obs = (
            obs.to(self.device)
            if obs is not None
            else self.build_obs(self._curr_state, self._curr_prev_action, self._curr_song_step)
        )
        self._env_initialized = True

    def _step_real_env(
        self,
        raw_action: torch.Tensor,
        add_noise: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any], torch.Tensor]:
        """Step real MJWarp env while avoiding double EMA/noise and returning exact applied action."""
        step_kwargs: dict[str, Any] = {}
        env_handles_ema = False
        env_handles_noise = False

        # Coordinate cleanly with env's optional flags
        if "add_noise" in self._env_step_params:
            step_kwargs["add_noise"] = add_noise
            env_handles_noise = True
        elif "deterministic" in self._env_step_params:
            step_kwargs["deterministic"] = not add_noise
            env_handles_noise = True
        elif "explore" in self._env_step_params:
            step_kwargs["explore"] = add_noise
            env_handles_noise = True

        if "apply_ema" in self._env_step_params:
            step_kwargs["apply_ema"] = True
            env_handles_ema = True

        # If env natively does EMA/noise inside step() (as specified for VirtuosoMJWarpEnv),
        # pass raw_action directly; otherwise compute applied action here.
        if env_handles_ema or env_handles_noise or getattr(self.env, "applies_ema_internally", True):
            action_in = raw_action.clamp(-1.0, 1.0)
            next_state, next_obs, reward, done, info = self.env.step(action_in, **step_kwargs)
            if isinstance(info, dict) and "applied_action" in info:
                applied_action = info["applied_action"].to(self.device)
            elif isinstance(info, dict) and "smoothed_action" in info:
                applied_action = info["smoothed_action"].to(self.device)
            else:
                # Fallback: read env.prev_action (updated by env.step for non-done envs)
                env_pa = self._read_env_prev_action()
                applied_action = torch.where(
                    done.unsqueeze(-1),
                    self.cfg.action_ema * action_in + (1.0 - self.cfg.action_ema) * self._curr_prev_action,
                    env_pa,
                )
        else:
            alpha = self.cfg.action_ema
            applied_action = alpha * raw_action + (1.0 - alpha) * self._curr_prev_action
            if add_noise:
                applied_action = applied_action + torch.randn_like(applied_action) * self._noise_scale
            applied_action = applied_action.clamp(-1.0, 1.0)
            next_state, next_obs, reward, done, info = self.env.step(applied_action)

        return (
            next_state.to(self.device),
            next_obs.to(self.device),
            reward.to(self.device),
            done.to(device=self.device, dtype=torch.bool),
            info if isinstance(info, dict) else {},
            applied_action,
        )

    @torch.no_grad()
    def collect_rollout(
        self,
        num_steps: int,
        mode: str = "policy",
        update_norms: bool = True,
    ) -> dict[str, float]:
        """Collect `num_steps` steps across all parallel MJWarp worlds into `replay_buffer`.

        Args:
            num_steps: Number of 50 Hz control steps per environment.
            mode: `"warmup"` (diverse contact-inducing exploration so KeyNetwork sees
                rich finger-key presses immediately) or `"policy"` (current policy +
                exploration noise).
            update_norms: Update world-model & policy/critic running normalizers.
        """
        from virtuoso_sharpa.rl.rewards import update_was_pressed

        self._ensure_env_reset()
        self.policy.eval()

        # Optional workspace-coverage exploration cohort (keeps outer keys well-modeled in WM)
        n_exp = int(self.num_envs * self.explore_cohort) if (mode == "policy" and self.explore_cohort > 0.0) else 0
        if n_exp > 0:
            exp_ly_bias = torch.empty((n_exp,), device=self.device).uniform_(-0.35, 0.05)
            exp_ry_bias = torch.empty((n_exp,), device=self.device).uniform_(-0.05, 0.35)
            exp_z_bias = torch.empty((n_exp,), device=self.device).uniform_(-0.25, 0.05)
            exp_f_bias = torch.empty((n_exp, 44), device=self.device).uniform_(-0.25, 0.25)

        # Smooth OU-like action state for warmup exploration
        if mode == "warmup":
            ou_action = torch.zeros((self.num_envs, ACTION_DIM), dtype=torch.float32, device=self.device)
            # Split envs: 45% downward key-pressing bias, 35% broad exploration, 20% near-policy
            n_press = int(0.45 * self.num_envs)
            n_rand = int(0.35 * self.num_envs)
            env_phase = torch.rand((self.num_envs, 1), device=self.device) * (2.0 * math.pi)
            env_freq = torch.empty((self.num_envs, 1), device=self.device).uniform_(0.15, 0.5)

        total_rew = 0.0
        max_p_key_seen = 0.0
        pressed_count = 0.0

        for step_i in range(num_steps):
            state_t = self._curr_state
            obs_t = self._curr_obs
            prev_act_t = self._curr_prev_action
            song_step_t = self._curr_song_step
            was_pressed_t = self._curr_was_pressed

            assert state_t is not None and obs_t is not None

            if mode == "warmup":
                # Smooth correlated random actions
                ou_action = 0.8 * ou_action + 0.45 * torch.randn_like(ou_action)
                raw_action = ou_action.clamp(-1.0, 1.0)

                # Cohort 1: active key-pressing trajectories (lower wrists toward white & black keys + finger curls)
                if n_press > 0:
                    wave = torch.sin(env_phase[:n_press] + step_i * env_freq[:n_press])
                    # Wrist delta indices: [dx, dy, dz, drx, dry, drz]
                    # Left wrist = [44:50], Right wrist = [50:56]
                    # Sweep dx across white keys (0.0) and recessed black keys (-0.45)
                    raw_action[:n_press, ACT_LEFT_WRIST.start + 0] = (-0.22 + 0.30 * torch.sin(env_phase[:n_press, 0] * 1.7 + step_i * 0.08)).clamp(-1.0, 1.0)
                    raw_action[:n_press, ACT_RIGHT_WRIST.start + 0] = (-0.22 + 0.30 * torch.cos(env_phase[:n_press, 0] * 1.7 + step_i * 0.08)).clamp(-1.0, 1.0)
                    # dz downward to press both elevated black keys and white keys
                    raw_action[:n_press, ACT_LEFT_WRIST.start + 2] = (-0.35 + 0.25 * wave[:, 0]).clamp(-1.0, 1.0)
                    raw_action[:n_press, ACT_RIGHT_WRIST.start + 2] = (-0.35 - 0.25 * wave[:, 0]).clamp(-1.0, 1.0)
                    # Lateral sweep along keyboard (y axis = index +1, covering A2..C6)
                    raw_action[:n_press, ACT_LEFT_WRIST.start + 1] = (0.40 * torch.cos(env_phase[:n_press, 0] + step_i * 0.1)).clamp(-1.0, 1.0)
                    raw_action[:n_press, ACT_RIGHT_WRIST.start + 1] = (0.40 * torch.sin(env_phase[:n_press, 0] + step_i * 0.1)).clamp(-1.0, 1.0)
                    # Gentle finger tapping
                    raw_action[:n_press, ACT_FINGERS] = (0.5 * raw_action[:n_press, ACT_FINGERS] + 0.35 * wave).clamp(-1.0, 1.0)

                # Cohort 3: policy + noise
                pol_start = n_press + n_rand
                if pol_start < self.num_envs:
                    raw_action[pol_start:] = self.policy(obs_t[pol_start:])
            else:
                raw_action = self.policy(obs_t)
                if n_exp > 0:
                    raw_action = raw_action.clone()
                    raw_action[:n_exp, ACT_LEFT_WRIST.start + 1] = (
                        raw_action[:n_exp, ACT_LEFT_WRIST.start + 1] + exp_ly_bias
                    ).clamp(-1.0, 1.0)
                    raw_action[:n_exp, ACT_RIGHT_WRIST.start + 1] = (
                        raw_action[:n_exp, ACT_RIGHT_WRIST.start + 1] + exp_ry_bias
                    ).clamp(-1.0, 1.0)
                    raw_action[:n_exp, ACT_LEFT_WRIST.start + 2] = (
                        raw_action[:n_exp, ACT_LEFT_WRIST.start + 2] + exp_z_bias
                    ).clamp(-1.0, 1.0)
                    raw_action[:n_exp, ACT_FINGERS] = (
                        raw_action[:n_exp, ACT_FINGERS] + exp_f_bias
                    ).clamp(-1.0, 1.0)

            next_state, next_obs, reward, done, info, applied_action = self._step_real_env(
                raw_action, add_noise=True
            )

            # Store transition (s_t, a_t_applied, a_{t-1}, song_step_t, done_t, was_pressed_t)
            self.replay_buffer.add(
                state=state_t,
                action=applied_action,
                prev_action=prev_act_t,
                song_step=song_step_t,
                done=done,
                was_pressed=was_pressed_t,
            )

            # Update running normalizers using valid (non-reset) transitions
            if update_norms:
                valid = ~done
                if valid.any():
                    self.world_model.update_normalizers(
                        state_t[valid], applied_action[valid], next_state[valid]
                    )
                self.policy.update_normalizer(obs_t)
                self.critic.update_normalizer(obs_t)

            # Track diagnostics
            total_rew += float(reward.mean().item())
            u_next = unpack_state(next_state)
            max_p_key_seen = max(max_p_key_seen, float(u_next.p_key.max().item()))
            pressed_count += float((u_next.p_key > self.cfg.key_press_threshold).float().sum(dim=-1).mean().item())

            # Update was_pressed (sync directly from env if available for exact parity)
            if hasattr(self.env, "was_pressed") and isinstance(self.env.was_pressed, torch.Tensor):
                next_was_pressed = self.env.was_pressed.to(device=self.device, dtype=torch.bool).clone()
            else:
                step_targets = self.song.get_step_targets(song_step_t.clamp(0, self.song_len - 1))
                next_was_pressed = update_was_pressed(
                    was_pressed_t,
                    u_next.p_key,
                    step_targets["note_onset"],
                    due_keys=step_targets["due_keys"],
                )
                next_was_pressed = torch.where(
                    done.unsqueeze(-1), torch.zeros_like(next_was_pressed), next_was_pressed
                )

            # Sync tracking state to post-step env state
            self._curr_state = next_state
            self._curr_obs = next_obs
            self._curr_was_pressed = next_was_pressed.to(torch.bool)
            self._curr_song_step = self._read_env_song_step()
            env_pa = self._read_env_prev_action()
            # If env doesn't expose prev_action, update locally (zeroing on done)
            if getattr(self.env, "prev_action", None) is None and getattr(self.env, "last_action", None) is None:
                self._curr_prev_action = torch.where(
                    done.unsqueeze(-1), torch.zeros_like(applied_action), applied_action
                )
            else:
                self._curr_prev_action = env_pa

            self.total_env_steps += self.num_envs

        return {
            "rollout_reward": total_rew / max(1, num_steps),
            "rollout_max_p_key": max_p_key_seen,
            "rollout_pressed_keys_per_step": pressed_count / max(1, num_steps),
        }

    # ------------------------------------------------------------------
    # World model, Policy (BPTT), and Critic (TD-lambda) updates
    # ------------------------------------------------------------------

    def update_world_model(self, num_updates: int | None = None) -> dict[str, float]:
        """Run `num_updates` gradient steps on the split world model (`K=10` rollout MSE)."""
        steps = int(num_updates) if num_updates is not None else self.cfg.wm_updates
        self.world_model.train()
        for p in self.world_model.parameters():
            p.requires_grad_(True)

        agg: dict[str, float] = {}
        valid_steps = 0

        for _ in range(steps):
            windows = self.replay_buffer.sample_windows(
                batch_size=self.cfg.wm_batch,
                horizon=self.cfg.K,
            )
            loss, metrics = self.world_model.compute_wm_loss(
                windows, K=self.cfg.K, active_key_boost=self.active_key_boost
            )

            self.wm_opt.zero_grad(set_to_none=True)
            loss.backward()

            if not _has_finite_grads(self.world_model.parameters()):
                self.wm_opt.zero_grad(set_to_none=True)
                continue

            grad_norm = torch.nn.utils.clip_grad_norm_(
                self.world_model.parameters(), self.cfg.wm_grad_clip
            )
            self.wm_opt.step()

            metrics["wm_grad_norm"] = float(grad_norm.item())
            for k, v in metrics.items():
                agg[k] = agg.get(k, 0.0) + v
            valid_steps += 1

        if valid_steps == 0:
            return {"wm_loss": float("nan"), "wm_grad_norm": float("nan")}
        return {k: v / valid_steps for k, v in agg.items()}

    def update_policy_and_critic(self) -> dict[str, float]:
        """Freeze WM -> `H=32` imagined BPTT policy step -> detached TD(lambda) critic step."""
        from virtuoso_sharpa.rl.rewards import (
            DEFAULT_REWARD_WEIGHTS,
            RewardWeights,
            compute_virtuoso_reward,
            update_was_pressed,
        )

        cur_tip_w = DEFAULT_REWARD_WEIGHTS.fingertip_tracking
        if self.tip_track_weight is not None:
            if self.tip_track_end is not None:
                frac = min(1.0, max(0.0, float(self.iteration) / float(self.tip_track_anneal_iters)))
                cur_tip_w = float(self.tip_track_weight) * (1.0 - frac) + float(self.tip_track_end) * frac
            else:
                cur_tip_w = float(self.tip_track_weight)
        cur_wrong_w = (
            float(self.wrong_key_weight)
            if self.wrong_key_weight is not None
            else DEFAULT_REWARD_WEIGHTS.wrong_key
        )
        cur_missed_w = (
            float(self.missed_key_weight)
            if self.missed_key_weight is not None
            else DEFAULT_REWARD_WEIGHTS.missed_key
        )
        rew_weights = RewardWeights(
            missed_key=cur_missed_w,
            fingertip_tracking=cur_tip_w,
            wrong_key=cur_wrong_w,
        )

        H = self.cfg.H
        B = self.cfg.policy_batch
        gamma = self.cfg.gamma
        lam = self.cfg.lam
        alpha = self.cfg.action_ema

        # 1. Freeze WM & Critic parameters during policy BPTT
        self.world_model.eval()
        for p in self.world_model.parameters():
            p.requires_grad_(False)
        self.critic.eval()
        for p in self.critic.parameters():
            p.requires_grad_(False)
        self.policy.train()

        max_start = max(0, self.song_len - H - 1)
        if self.endpoint_start_frac > 0.0 and self.song_len > H + 40:
            n_early = int(B * self.endpoint_start_frac * 0.5)
            n_late = int(B * self.endpoint_start_frac * 0.5)
            n_unif = B - n_early - n_late
            s_u = self.replay_buffer.sample_starts(batch_size=n_unif, max_song_step=max_start)
            s_e = self.replay_buffer.sample_starts(batch_size=n_early, max_song_step=24)
            s_l = self.replay_buffer.sample_starts(
                batch_size=n_late,
                min_song_step=max(0, self.song_len - H - 40),
                max_song_step=max_start,
            )
            state = torch.cat([s_u.state, s_e.state, s_l.state], dim=0)
            prev_action = torch.cat([s_u.prev_action, s_e.prev_action, s_l.prev_action], dim=0)
            song_step = torch.cat([s_u.song_step, s_e.song_step, s_l.song_step], dim=0)
            was_pressed = torch.cat([s_u.was_pressed, s_e.was_pressed, s_l.was_pressed], dim=0)
        else:
            starts = self.replay_buffer.sample_starts(
                batch_size=B,
                max_song_step=max_start if self.song_len > H else None,
            )
            state = starts.state
            prev_action = starts.prev_action
            song_step = starts.song_step
            was_pressed = starts.was_pressed

        obs_det_list: list[torch.Tensor] = []
        rew_det_list: list[torch.Tensor] = []

        discounted_return = torch.zeros((B,), dtype=torch.float32, device=self.device)
        discount = 1.0
        comp_agg: dict[str, float] = {}

        for h in range(H):
            obs_h = self.build_obs(state, prev_action, song_step)
            raw_action = self.policy(obs_h)
            action = alpha * raw_action + (1.0 - alpha) * prev_action

            next_state = self.world_model.step(state, action)
            u_next = unpack_state(next_state)
            x_tip_xyz = u_next.x_tip.reshape(B, NUM_FINGERTIPS, 3)

            clamped_step = song_step.clamp(0, self.song_len - 1)
            step_targets = self.song.get_step_targets(clamped_step)

            r_h, comp = compute_virtuoso_reward(
                p_key=u_next.p_key,
                v_key=u_next.v_key,
                x_tip=x_tip_xyz,
                action=action,
                prev_action=prev_action,
                step_targets=step_targets,
                was_pressed_mask=was_pressed,
                weights=rew_weights,
                soft_restrike=True,
            )

            # Optional horizontal (XY-only) fingertip alignment bonus (zero Z conflict with key pressing)
            if self.xy_tip_weight != 0.0:
                xy_diff = x_tip_xyz[..., :2] - step_targets["fingertip_target_pos"][..., :2]
                xy_dist = torch.sqrt((xy_diff * xy_diff).sum(dim=-1) + 1e-8)
                xy_pen = F.smooth_l1_loss(xy_dist, torch.zeros_like(xy_dist), beta=0.01, reduction="none")
                r_xy = self.xy_tip_weight * (step_targets["fingertip_active"] * xy_pen).sum(dim=-1)
                r_h = r_h + r_xy

            discounted_return = discounted_return + discount * r_h
            discount *= gamma

            obs_det_list.append(obs_h.detach())
            rew_det_list.append(r_h.detach())

            if isinstance(comp, dict):
                for ck, cv in comp.items():
                    val = float(cv.detach().mean().item()) if isinstance(cv, torch.Tensor) else float(cv)
                    comp_agg[ck] = comp_agg.get(ck, 0.0) + val

            with torch.no_grad():
                was_pressed = update_was_pressed(
                    was_pressed,
                    u_next.p_key.detach(),
                    step_targets["note_onset"],
                    due_keys=step_targets["due_keys"],
                ).to(torch.bool)

            state = next_state
            prev_action = action
            song_step = (song_step + 1).clamp(max=self.song_len - 1)

        # Terminal bootstrap value (with grad flowing through state & prev_action!)
        obs_H = self.build_obs(state, prev_action, song_step)
        v_H = self.critic(obs_H)
        obs_det_list.append(obs_H.detach())

        j_theta = (discounted_return + discount * v_H).mean()
        policy_loss = -j_theta

        self.policy_opt.zero_grad(set_to_none=True)
        policy_loss.backward()

        policy_skipped = 0.0
        if _has_finite_grads(self.policy.parameters()):
            # Exact Virtuoso per-element gradient clip (0.1) + global norm clip (1.0)
            elem_clip = self.cfg.policy_elem_grad_clip
            for p in self.policy.parameters():
                if p.grad is not None:
                    p.grad.clamp_(-elem_clip, elem_clip)
            pol_grad_norm = float(
                torch.nn.utils.clip_grad_norm_(
                    self.policy.parameters(), self.cfg.policy_grad_clip
                ).item()
            )
            self.policy_opt.step()
            if self.policy_ema is not None:
                with torch.no_grad():
                    d = self.policy_ema_decay
                    for p_ema, p_cur in zip(self.policy_ema.parameters(), self.policy.parameters()):
                        p_ema.mul_(d).add_(p_cur, alpha=1.0 - d)
                    for b_ema, b_cur in zip(self.policy_ema.buffers(), self.policy.buffers()):
                        b_ema.copy_(b_cur)
        else:
            self.policy_opt.zero_grad(set_to_none=True)
            pol_grad_norm = float("nan")
            policy_skipped = 1.0

        # 2. Critic update on detached TD(lambda=0.95) returns with Huber loss
        for p in self.critic.parameters():
            p.requires_grad_(True)
        self.critic.train()

        obs_seq = torch.stack(obs_det_list, dim=0)  # [H+1, B, OBS_DIM]
        rewards_seq = torch.stack(rew_det_list, dim=0)  # [H, B]

        with torch.no_grad():
            v_all = self.critic(obs_seq.reshape((H + 1) * B, OBS_DIM)).reshape(H + 1, B)
            td_returns = compute_td_lambda_returns(rewards_seq, v_all, gamma=gamma, lam=lam)

        obs_flat = obs_seq[:H].reshape(H * B, OBS_DIM)
        ret_flat = td_returns.reshape(H * B)
        total_samples = H * B

        perm = torch.randperm(total_samples, device=self.device)
        mb_size = max(1, total_samples // self.critic_minibatches)

        critic_loss_acc = 0.0
        critic_grad_acc = 0.0
        critic_steps = 0

        for start in range(0, total_samples, mb_size):
            idx = perm[start : start + mb_size]
            pred_v = self.critic(obs_flat[idx])
            c_loss = F.huber_loss(pred_v, ret_flat[idx], delta=self.critic_huber_delta)

            self.critic_opt.zero_grad(set_to_none=True)
            c_loss.backward()
            if not _has_finite_grads(self.critic.parameters()):
                self.critic_opt.zero_grad(set_to_none=True)
                continue
            c_gnorm = float(
                torch.nn.utils.clip_grad_norm_(
                    self.critic.parameters(), self.cfg.critic_grad_clip
                ).item()
            )
            self.critic_opt.step()

            critic_loss_acc += float(c_loss.detach().item())
            critic_grad_acc += c_gnorm
            critic_steps += 1

        metrics: dict[str, float] = {
            "policy_return": float(j_theta.detach().item()),
            "imagined_step_reward": float(rewards_seq.mean().item()),
            "imagined_v_H": float(v_H.detach().mean().item()),
            "policy_grad_norm": pol_grad_norm,
            "policy_skipped": policy_skipped,
            "critic_loss": critic_loss_acc / max(1, critic_steps),
            "critic_grad_norm": critic_grad_acc / max(1, critic_steps),
            "td_return_mean": float(td_returns.mean().item()),
        }
        for ck, cv in comp_agg.items():
            metrics[f"imag_{ck}"] = cv / float(H)
        return metrics

    # ------------------------------------------------------------------
    # Real-sim deterministic evaluation
    # ------------------------------------------------------------------

    @torch.no_grad()
    def evaluate_policy(self, policy_override: Any | None = None) -> dict[str, float]:
        """Run deterministic full-song evaluation on real MJWarp simulator."""
        from virtuoso_sharpa.music.song import compute_note_f1

        eval_env = self.eval_env if self.eval_env is not None else self.env
        pol = policy_override if policy_override is not None else self.policy
        pol.eval()

        # If env provides a built-in deterministic evaluation method, prefer it
        if hasattr(eval_env, "evaluate_policy") and callable(eval_env.evaluate_policy):
            return eval_env.evaluate_policy(pol)

        # Otherwise run explicit deterministic full-song rollout from song_step=0
        reset_sig = inspect.signature(eval_env.reset).parameters
        reset_kwargs: dict[str, Any] = {}
        if "deterministic" in reset_sig:
            reset_kwargs["deterministic"] = True
        if "song_start_steps" in reset_sig:
            n_eval = int(getattr(eval_env, "num_envs", getattr(eval_env, "nworld", 1)))
            reset_kwargs["song_start_steps"] = torch.zeros(n_eval, dtype=torch.long, device=self.device)
        elif "start_step" in reset_sig:
            reset_kwargs["start_step"] = 0

        res = eval_env.reset(**reset_kwargs)
        if isinstance(res, tuple):
            state, obs = res[0].to(self.device), res[1].to(self.device)
        else:
            state = res.to(self.device)
            obs = None

        T = self.song_len
        p_key_traj = torch.zeros((T, NUM_KEYS), dtype=torch.float32, device=self.device)
        total_reward = 0.0

        eval_step_params = set(inspect.signature(eval_env.step).parameters.keys())
        step_kwargs: dict[str, Any] = {}
        if "add_noise" in eval_step_params:
            step_kwargs["add_noise"] = False
        elif "deterministic" in eval_step_params:
            step_kwargs["deterministic"] = True
        elif "explore" in eval_step_params:
            step_kwargs["explore"] = False

        prev_action = torch.zeros((state.shape[0], ACTION_DIM), dtype=torch.float32, device=self.device)
        alpha = self.cfg.action_ema
        env_handles_ema = "apply_ema" in eval_step_params or getattr(eval_env, "applies_ema_internally", True)
        if "apply_ema" in eval_step_params:
            step_kwargs["apply_ema"] = True

        for t in range(T):
            if obs is None:
                step_t = torch.full((state.shape[0],), t, dtype=torch.long, device=self.device)
                obs = self.build_obs(state, prev_action, step_t)

            raw_action = self.policy(obs)
            if env_handles_ema:
                action_in = raw_action.clamp(-1.0, 1.0)
            else:
                action_in = (alpha * raw_action + (1.0 - alpha) * prev_action).clamp(-1.0, 1.0)
                prev_action = action_in

            next_state, next_obs, reward, done, info = eval_env.step(action_in, **step_kwargs)
            next_state = next_state.to(self.device)
            next_obs = next_obs.to(self.device)
            u_next = unpack_state(next_state)

            # Record env 0 key depression trace (if env 0 auto-reset on final step, use terminal state if provided)
            if isinstance(info, dict) and "terminal_p_key" in info and bool(done[0].item()):
                p_key_traj[t] = info["terminal_p_key"][0].to(self.device)
            else:
                p_key_traj[t] = u_next.p_key[0]
            total_reward += float(reward[0].item())

            state = next_state
            obs = next_obs

        # If we shared self.env for eval, mark it needing re-reset for training
        if eval_env is self.env:
            self._env_initialized = False

        f1_dict = compute_note_f1(
            p_key_traj,
            self.song.due_keys[:T].to(self.device),
            threshold=self.cfg.key_press_threshold,
        )
        return {
            "eval_f1": float(f1_dict["f1"]),
            "eval_precision": float(f1_dict["precision"]),
            "eval_recall": float(f1_dict["recall"]),
            "eval_reward": total_reward,
            "eval_mean_reward": total_reward / max(1, T),
            "eval_max_p_key": float(p_key_traj.max().item()),
        }

    # ------------------------------------------------------------------
    # Checkpointing & logging
    # ------------------------------------------------------------------

    def save_checkpoint(self, path: str | Path, use_ema_policy: bool = False) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        pol_to_save = self.policy_ema if (use_ema_policy and self.policy_ema is not None) else self.policy
        payload = {
            "iteration": self.iteration,
            "total_env_steps": self.total_env_steps,
            "best_f1": self.best_f1,
            "elapsed_sec": time.perf_counter() - self.start_time,
            "cfg": dataclasses.asdict(self.cfg),
            "policy": pol_to_save.state_dict(),
            "critic": self.critic.state_dict(),
            "world_model": self.world_model.state_dict(),
            "policy_opt": self.policy_opt.state_dict(),
            "critic_opt": self.critic_opt.state_dict(),
            "wm_opt": self.wm_opt.state_dict(),
        }
        torch.save(payload, path)
        return path

    def load_checkpoint(self, path: str | Path, load_optimizers: bool = True) -> dict[str, Any]:
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.policy.load_state_dict(ckpt["policy"])
        if self.policy_ema is not None:
            self.policy_ema.load_state_dict(ckpt["policy"])
        self.critic.load_state_dict(ckpt["critic"])
        self.world_model.load_state_dict(ckpt["world_model"])
        if load_optimizers:
            if "policy_opt" in ckpt:
                self.policy_opt.load_state_dict(ckpt["policy_opt"])
            if "critic_opt" in ckpt:
                self.critic_opt.load_state_dict(ckpt["critic_opt"])
            if "wm_opt" in ckpt:
                self.wm_opt.load_state_dict(ckpt["wm_opt"])
        self.iteration = int(ckpt.get("iteration", 0))
        self.total_env_steps = int(ckpt.get("total_env_steps", 0))
        self.best_f1 = float(ckpt.get("best_f1", -1.0))
        return ckpt

    def _log_metrics(self, record: dict[str, Any]) -> None:
        with self.metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

    # ------------------------------------------------------------------
    # Full training entrypoint
    # ------------------------------------------------------------------

    def warmup(
        self,
        wm_warmup_steps: int | None = None,
        collect_steps: int | None = None,
        collect_mode: str = "warmup",
    ) -> dict[str, float]:
        """Collect initial contact-rich trajectories and run warm-up WM training."""
        n_collect = int(collect_steps) if collect_steps is not None else self.warmup_collect_steps
        n_collect = max(n_collect, self.cfg.K + 4)
        n_wm = int(wm_warmup_steps) if wm_warmup_steps is not None else self.cfg.wm_warmup

        # When endpoint_start_frac > 0, seed a subset of envs at song start & near song end
        if self.endpoint_start_frac > 0.0 and self.song_len > 60:
            self._ensure_env_reset()
            n_seed = max(1, int(self.num_envs * min(0.25, self.endpoint_start_frac)))
            reset_sig = inspect.signature(self.env.reset).parameters
            if "env_ids" in reset_sig and "song_start_steps" in reset_sig:
                e_ids = torch.arange(0, n_seed, device=self.device, dtype=torch.long)
                s_zero = torch.zeros((n_seed,), device=self.device, dtype=torch.long)
                state, obs = self.env.reset(env_ids=e_ids, song_start_steps=s_zero)
                if 2 * n_seed <= self.num_envs:
                    l_ids = torch.arange(n_seed, 2 * n_seed, device=self.device, dtype=torch.long)
                    s_late = torch.full((n_seed,), max(0, self.song_len - 48), device=self.device, dtype=torch.long)
                    state, obs = self.env.reset(env_ids=l_ids, song_start_steps=s_late)
                self._curr_state = state.to(self.device)
                self._curr_obs = obs.to(self.device)
                self._curr_song_step = self._read_env_song_step()
                self._curr_prev_action = self._read_env_prev_action()

        t0 = time.perf_counter()
        rollout_stats = self.collect_rollout(num_steps=n_collect, mode=collect_mode, update_norms=True)
        collect_dt = time.perf_counter() - t0

        t1 = time.perf_counter()
        wm_stats: dict[str, float] = {}
        first_wm_loss: float | None = None
        if n_wm > 0:
            chunk = max(1, min(20, n_wm))
            done_steps = 0
            while done_steps < n_wm:
                step_n = min(chunk, n_wm - done_steps)
                wm_stats = self.update_world_model(num_updates=step_n)
                if first_wm_loss is None:
                    first_wm_loss = wm_stats.get("wm_loss")
                done_steps += step_n
        wm_dt = time.perf_counter() - t1

        summary = {
            "phase": "warmup",
            "warmup_collect_steps": n_collect,
            "warmup_wm_updates": n_wm,
            "warmup_collect_sec": collect_dt,
            "warmup_wm_sec": wm_dt,
            "warmup_wm_loss_start": first_wm_loss if first_wm_loss is not None else float("nan"),
            **rollout_stats,
            **wm_stats,
        }
        self._log_metrics(summary)
        print(
            f"[Warmup] collected {n_collect}x{self.num_envs} steps ({collect_dt:.1f}s) "
            f"max_p_key={rollout_stats['rollout_max_p_key']:.3f} | "
            f"WM {n_wm} iters ({wm_dt:.1f}s) loss: {summary['warmup_wm_loss_start']:.4f} -> "
            f"{wm_stats.get('wm_loss', float('nan')):.4f}",
            flush=True,
        )
        return summary

    def train(
        self,
        max_iters: int = 1000,
        max_minutes: float = 30.0,
        wm_warmup_steps: int | None = None,
        warmup_collect_steps: int | None = None,
        eval_interval: int | None = None,
        skip_warmup: bool = False,
        warmup_mode: str = "warmup",
    ) -> dict[str, Any]:
        """Run full Virtuoso warm-up + main loop until `target_f1`, `max_iters`, or `max_minutes`."""
        self.start_time = time.perf_counter()
        eval_every = int(eval_interval) if eval_interval is not None else self.cfg.eval_interval

        if not skip_warmup and self.replay_buffer.size <= self.cfg.K:
            self.warmup(
                wm_warmup_steps=wm_warmup_steps,
                collect_steps=warmup_collect_steps,
                collect_mode=warmup_mode,
            )

        stop_reason = "max_iters"
        last_eval: dict[str, float] = {}

        for _ in range(max_iters):
            self.iteration += 1
            iter_t0 = time.perf_counter()

            # (a) Collect rollout chunk in real MJWarp
            rollout_stats = self.collect_rollout(
                num_steps=self.cfg.rollout_steps,
                mode="policy",
                update_norms=True,
            )

            # (b) World-model updates
            wm_stats = self.update_world_model(num_updates=self.cfg.wm_updates)

            # (c) & (d) Imagined BPTT policy update + TD(lambda) critic update
            rl_stats = self.update_policy_and_critic()

            iter_dt = time.perf_counter() - iter_t0
            elapsed_min = (time.perf_counter() - self.start_time) / 60.0

            record: dict[str, Any] = {
                "iter": self.iteration,
                "total_env_steps": self.total_env_steps,
                "iter_sec": iter_dt,
                "elapsed_min": elapsed_min,
                **rollout_stats,
                **wm_stats,
                **rl_stats,
            }

            # (e) Periodic real-sim evaluation & checkpointing
            do_eval = (eval_every > 0 and self.iteration % eval_every == 0)
            if do_eval:
                eval_t0 = time.perf_counter()
                eval_stats = self.evaluate_policy(self.policy)
                used_ema = False
                if self.policy_ema is not None:
                    ema_stats = self.evaluate_policy(self.policy_ema)
                    eval_stats["eval_ema_f1"] = float(ema_stats["eval_f1"])
                    if ema_stats["eval_f1"] > eval_stats["eval_f1"]:
                        eval_stats = {**ema_stats, "eval_raw_f1": eval_stats["eval_f1"], "eval_ema_f1": ema_stats["eval_f1"]}
                        used_ema = True
                eval_stats["eval_sec"] = time.perf_counter() - eval_t0
                record.update(eval_stats)
                last_eval = eval_stats

                self.save_checkpoint(self.checkpoint_dir / "latest.pt")
                if eval_stats["eval_f1"] > self.best_f1:
                    self.best_f1 = eval_stats["eval_f1"]
                    self.save_checkpoint(self.checkpoint_dir / "best.pt", use_ema_policy=used_ema)

                print(
                    f"[Iter {self.iteration:4d} | {elapsed_min:5.1f}m] "
                    f"EVAL F1={eval_stats['eval_f1']:.4f} "
                    f"(P={eval_stats['eval_precision']:.4f}, R={eval_stats['eval_recall']:.4f}, "
                    f"best={self.best_f1:.4f}) | "
                    f"wm={wm_stats['wm_loss']:.4f} "
                    f"imag_ret={rl_stats['policy_return']:.2f} "
                    f"c_loss={rl_stats['critic_loss']:.4f}",
                    flush=True,
                )

                self._log_metrics(record)
                if eval_stats["eval_f1"] >= self.cfg.target_f1:
                    stop_reason = f"target_f1_reached ({eval_stats['eval_f1']:.4f} >= {self.cfg.target_f1})"
                    break
            else:
                self._log_metrics(record)
                if self.iteration == 1 or self.iteration % 5 == 0:
                    print(
                        f"[Iter {self.iteration:4d} | {elapsed_min:5.1f}m | {iter_dt:.2f}s] "
                        f"wm={wm_stats['wm_loss']:.4f} (p={wm_stats['wm_mse_p_key']:.4f}, "
                        f"tip={wm_stats['wm_mse_x_tip']:.4f}) | "
                        f"imag_ret={rl_stats['policy_return']:.2f} "
                        f"real_rew={rollout_stats['rollout_reward']:.3f} "
                        f"c_loss={rl_stats['critic_loss']:.4f}",
                        flush=True,
                    )

            if max_minutes > 0 and elapsed_min >= max_minutes:
                stop_reason = f"max_minutes_reached ({elapsed_min:.2f}m >= {max_minutes}m)"
                break

        # Final checkpoint & evaluation if not evaluated on last iteration
        self.save_checkpoint(self.checkpoint_dir / "latest.pt")
        if not last_eval:
            last_eval = self.evaluate_policy()
            if last_eval["eval_f1"] > self.best_f1:
                self.best_f1 = last_eval["eval_f1"]
                self.save_checkpoint(self.checkpoint_dir / "best.pt")

        print(
            f"[Done] stop_reason={stop_reason} | iters={self.iteration} | "
            f"best_f1={self.best_f1:.4f} | last_f1={last_eval.get('eval_f1', float('nan')):.4f}",
            flush=True,
        )
        return {
            "stop_reason": stop_reason,
            "iteration": self.iteration,
            "best_f1": self.best_f1,
            "last_eval": last_eval,
            "elapsed_min": (time.perf_counter() - self.start_time) / 60.0,
        }
