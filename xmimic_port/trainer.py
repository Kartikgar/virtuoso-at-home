"""XMimic JAX/XLA Differentiable World-Model BPTT Trainer for 146-DoF Piano Playing.

Compiles the entire training iteration chunk (`chunk_size` iterations of:
  1. ThinPianoPhysics MuJoCo Warp CUDA-graphed collection + normalizer updates
  2. Split Robot+Key World Model K=10 autoregressive updates
  3. H=32 BPTT imagination with hoisted music-score encoder + robust cotangent
     clipping + MuonAdam + Policy EMA
  4. Detached TD(lambda=0.95) Huber-loss Critic regression
) into ONE donated-buffer XLA program (`make_chunk`), zero host sync inside a chunk!

Deterministic full-song evaluation runs in a dedicated 1-world `ThinPianoPhysics`
instance using the exact same `assets/virtuoso_146dof.xml`, `DualTianjiArmIK`,
`TwinkleTwinkleRousseau` score, and `compute_note_f1(threshold=0.5)` metric.
"""

from __future__ import annotations

from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from . import buffer as rb
from . import nets, optim
from .config import (
    ACTION_DIM,
    ACT_FINGERS,
    ACT_WRISTS,
    NUM_FINGERTIPS,
    NUM_KEYS,
    NUM_ROBOT_JOINTS,
    OBS_DIM,
    STATE_DIM,
    TIP_POS_DIM,
    TOTAL_DOFS,
    XMimicPianoConfig,
    parse_widths,
)
from .rewards import compute_virtuoso_reward, update_was_pressed
from .song import compute_note_f1, load_song_jax
from .thin_physics import ThinPianoPhysics

F32 = jnp.float32
sg = jax.lax.stop_gradient


# ---------------------------------------------------------------------------
# XMimic robust per-step cotangent clipping (from third_party/xmimic/xmimic/fast.py)
# ---------------------------------------------------------------------------

def _median_fast(n: jnp.ndarray) -> jnp.ndarray:
    """Exact batch median without XLA's slow multi-kernel sort."""
    return jnp.median(n)


@jax.custom_vjp
def _gclip(carry: Any, k: jnp.ndarray) -> Any:
    """Identity forward; in backward clips each rollout's cotangent norm to `k * median(norm)`."""
    return carry


def _gclip_bwd(k: jnp.ndarray, g: Any):
    n = jnp.sqrt(
        sum(
            jnp.sum(jnp.square(x.astype(F32)).reshape((x.shape[0], -1)), axis=-1)
            for x in jax.tree.leaves(g)
        )
    )
    med = jnp.median(n)
    s = jnp.minimum(1.0, k * med / (n + 1e-30))
    scaled = jax.tree.map(lambda x: x * s.reshape((-1,) + (1,) * (x.ndim - 1)).astype(x.dtype), g)
    return scaled, jnp.zeros_like(k)


_gclip.defvjp(lambda carry, k: (carry, k), _gclip_bwd)


def _huber_loss(pred: jnp.ndarray, target: jnp.ndarray, delta: float = 1.0) -> jnp.ndarray:
    diff = pred - target
    abs_d = jnp.abs(diff)
    return jnp.mean(jnp.where(abs_d <= delta, 0.5 * diff * diff, delta * (abs_d - 0.5 * delta)))


class XMimicPianoTrainer:
    """End-to-end XMimic JAX/XLA trainer & real-sim evaluator for Virtuoso 146-DoF piano."""

    def __init__(self, cfg: XMimicPianoConfig) -> None:
        self.cfg = c = cfg
        self.song_jax, self.song_summary = load_song_jax(
            c.song,
            metadata_path=c.metadata_path,
        )
        self.song_len = int(self.song_summary["num_steps"])

        # Training simulator (N parallel worlds in ThinPianoPhysics CUDA graph)
        self.phys = ThinPianoPhysics(
            xml_path=c.xml_path,
            metadata_path=c.metadata_path,
            num_envs=c.num_envs,
            nconmax=c.nconmax,
            njmax=c.njmax,
            graph_mode=c.phys_graph,
        )
        # Dedicated 1-world deterministic real-sim evaluator (same exact XML & IK)
        self.eval_phys = ThinPianoPhysics(
            xml_path=c.xml_path,
            metadata_path=c.metadata_path,
            num_envs=1,
            nconmax=c.nconmax,
            njmax=c.njmax,
            graph_mode=c.phys_graph,
        )

        self.use_muon = c.optimizer == "muon"

    def init(self, key: jax.Array) -> tuple[dict[str, Any], dict[str, Any]]:
        """Initialize `(consts, carry)` pytrees on GPU."""
        c = self.cfg
        N = c.num_envs
        ks = jax.random.split(key, 6)

        wm, wm_b = nets.wm_init(
            ks[0],
            robot_hidden=parse_widths(c.robot_hidden),
            key_hidden=parse_widths(c.key_hidden),
            norm=c.wm_norm,
        )
        pi, pi_b = nets.pi_init(
            ks[1],
            arch=c.policy_arch,
            enc_hidden=parse_widths(c.enc_hidden),
            z_dim=c.z_dim,
            dec_hidden=parse_widths(c.dec_hidden),
            flat_hidden=parse_widths(c.flat_pi_hidden),
            norm=c.pi_norm,
            out_gain=c.pi_out_gain,
        )
        critic, critic_b = nets.critic_init(
            ks[2],
            hidden=parse_widths(c.critic_hidden),
            norm=c.critic_norm,
        )

        self.wm_mask = nets.wm_muon_mask(wm, enable_muon=self.use_muon)
        self.pi_mask = nets.pi_muon_mask(pi, enable_muon=self.use_muon)
        self.critic_mask = jax.tree.map(lambda _: False, critic)

        # Initial env state: all worlds at home keyframe, randomized song start steps
        q_home = jnp.asarray(self.phys.q_home_np, dtype=F32)
        x_tip_home = jnp.asarray(self.phys.x_tip_home_np, dtype=F32)
        song_step0 = self._sample_reset_song_steps(ks[3], N)
        env = {
            "qpos": jnp.broadcast_to(q_home[None], (N, TOTAL_DOFS)).copy(),
            "qvel": jnp.zeros((N, TOTAL_DOFS), dtype=F32),
            "warm": jnp.zeros((N, TOTAL_DOFS), dtype=F32),
            "x_tip": jnp.broadcast_to(x_tip_home[None], (N, TIP_POS_DIM)).copy(),
            "prev_action": jnp.zeros((N, ACTION_DIM), dtype=F32),
            "song_step": song_step0,
            "ep_step": jnp.zeros((N,), dtype=jnp.int32),
            "was_pressed": jnp.zeros((N, NUM_KEYS), dtype=jnp.bool_),
        }

        buf = rb.init(c.buffer_steps, N)

        carry = {
            "env": env,
            "buf": buf,
            "wm": wm,
            "wm_b": wm_b,
            "opt_wm": optim.init(wm, self.wm_mask),
            "pi": pi,
            "pi_b": pi_b,
            "avg": jax.tree.map(jnp.copy, (pi, pi_b)),
            "avg_n": jnp.zeros((), dtype=jnp.int32),
            "opt_pi": optim.init(pi, self.pi_mask),
            "critic": critic,
            "critic_b": critic_b,
            "opt_v": optim.init(critic, self.critic_mask),
            "key": ks[4],
            "it": jnp.zeros((), dtype=jnp.int32),
            "sim_steps": jnp.zeros((), dtype=F32),
            "nonfinite": jnp.zeros((), dtype=jnp.int32),
        }

        robot_out_scale = np.concatenate(
            [
                np.full((NUM_ROBOT_JOINTS,), c.wm_sigma_q_robot, dtype=np.float32),
                np.full((NUM_ROBOT_JOINTS,), c.wm_sigma_dq_robot, dtype=np.float32),
                np.full((TIP_POS_DIM,), c.wm_sigma_x_tip, dtype=np.float32),
            ]
        )
        key_out_scale = np.asarray([c.wm_sigma_p_key, c.wm_sigma_v_key], dtype=np.float32)
        noise_scale = np.empty((ACTION_DIM,), dtype=np.float32)
        noise_scale[ACT_FINGERS] = float(c.noise_finger)
        noise_scale[ACT_WRISTS] = float(c.noise_palm)

        consts = {
            "song": self.song_jax,
            "key_press_pos": jnp.asarray(self.phys.key_press_pos_np, dtype=F32),
            "key_is_black": jnp.asarray(self.phys.key_is_black_np, dtype=F32),
            "robot_out_scale": jnp.asarray(robot_out_scale, dtype=F32),
            "key_out_scale": jnp.asarray(key_out_scale, dtype=F32),
            "q_home": q_home,
            "x_tip_home": x_tip_home,
            "noise_scale": jnp.asarray(noise_scale, dtype=F32),
        }

        strong = lambda x: jnp.asarray(x, dtype=x.dtype) if isinstance(x, jax.Array) and x.weak_type else x
        return jax.tree.map(strong, consts), jax.tree.map(strong, carry)

    def _sample_reset_song_steps(self, key: jax.Array, N: int) -> jnp.ndarray:
        """Sample randomized song start steps with optional early-start coverage for Key 27."""
        max_start = max(1, self.song_len - 32)
        k1, k2 = jax.random.split(key)
        unif = jax.random.randint(k1, (N,), 0, max_start, dtype=jnp.int32)
        if self.cfg.endpoint_start_frac > 0.0 and max_start > 24:
            # Ensure ~10% of resets start right at t=0 so full-song opening (Key 27) is rich in buffer
            is_zero = jax.random.uniform(k2, (N,)) < (0.5 * self.cfg.endpoint_start_frac)
            return jnp.where(is_zero, jnp.zeros((N,), dtype=jnp.int32), unif)
        return unif

    def _tip_weight_at(self, it: jnp.ndarray) -> jnp.ndarray:
        c = self.cfg
        if c.fingertip_tracking_end == c.fingertip_tracking_weight:
            return jnp.asarray(c.fingertip_tracking_weight, dtype=F32)
        frac = jnp.clip(it.astype(F32) / max(1.0, float(c.fingertip_anneal_iters)), 0.0, 1.0)
        return c.fingertip_tracking_weight * (1.0 - frac) + c.fingertip_tracking_end * frac

    def _policy_lr_at(self, it: jnp.ndarray) -> jnp.ndarray:
        c = self.cfg
        if c.lr_cosine_iters <= 0 or c.policy_lr_min >= c.policy_lr:
            return jnp.asarray(c.policy_lr, dtype=F32)
        prog = jnp.clip(it.astype(F32) / float(c.lr_cosine_iters), 0.0, 1.0)
        return c.policy_lr_min + 0.5 * (c.policy_lr - c.policy_lr_min) * (1.0 + jnp.cos(jnp.pi * prog))

    # ------------------------------------------------------------------
    # 1. Real-sim Collection Step (ThinPianoPhysics CUDA graph inside XLA)
    # ------------------------------------------------------------------

    def _collect_step_with_raw_action(
        self,
        consts: dict[str, Any],
        carry: dict[str, Any],
        raw_action: jnp.ndarray,
        key: jax.Array,
    ) -> tuple[dict[str, Any], dict[str, jnp.ndarray]]:
        c = self.cfg
        N = c.num_envs
        env = carry["env"]
        song = consts["song"]
        k_noise, k_rst = jax.random.split(key)

        pre_state = self.phys.extract_state(env["qpos"], env["qvel"], env["x_tip"])
        prev_action_before = env["prev_action"]
        was_pressed_before = env["was_pressed"]
        cur_step = jnp.clip(env["song_step"], 0, self.song_len - 1)
        goal_t = song["goal_table"][cur_step]

        # EMA smoothing + exploration noise
        alpha = float(c.action_ema)
        applied_action = alpha * jnp.clip(raw_action, -1.0, 1.0) + (1.0 - alpha) * prev_action_before
        applied_action = applied_action + jax.random.normal(k_noise, applied_action.shape, dtype=F32) * consts["noise_scale"]
        applied_action = jnp.clip(applied_action, -1.0, 1.0)

        # Single CUDA-graphed MuJoCo Warp call for 5 physics substeps + fingertip gathering
        qpos1, qvel1, warm1, x_tip1 = self.phys.step(
            env["qpos"],
            env["qvel"],
            env["warm"],
            applied_action,
            wrist_pos_scale=c.wrist_pos_scale,
            wrist_rot_scale=c.wrist_rot_scale,
        )
        post_state = self.phys.extract_state(qpos1, qvel1, x_tip1)
        q_r, dq_r, x_tip_pre, p_pre, v_pre = nets.unpack_state(pre_state)
        _, _, x_tip_post, p_post, v_post = nets.unpack_state(post_state)

        # Real-sim reward for monitoring
        rew, _ = compute_virtuoso_reward(
            p_key=p_post,
            v_key=v_post,
            x_tip=x_tip_post,
            action=applied_action,
            prev_action=prev_action_before,
            due_keys=song["due_keys"][cur_step],
            held_keys=song["held_keys"][cur_step],
            tip_active=song["tip_active"][cur_step],
            tip_target_pos=song["tip_target_pos"][cur_step],
            was_pressed_mask=was_pressed_before,
            w_missed=c.missed_key_weight,
            w_wrong=c.wrong_key_weight,
            w_bounce=c.key_bounce_weight,
            w_restrike=c.restrike_weight,
            w_tip=self._tip_weight_at(carry["it"]),
            w_xy_tip=c.xy_tip_weight,
            w_rate=c.action_rate_weight,
            w_jitter=c.action_jitter_weight,
            soft_restrike=False,
        )

        was_pressed1 = update_was_pressed(
            was_pressed_before,
            p_post,
            song["note_onset"][cur_step],
            threshold=c.key_press_threshold,
            due_keys=song["due_keys"][cur_step],
        )

        ep_step1 = env["ep_step"] + 1
        song_step1 = env["song_step"] + 1
        nonfinite = ~jnp.all(jnp.isfinite(post_state), axis=-1)
        done = (ep_step1 >= c.max_episode_steps) | (song_step1 >= self.song_len) | nonfinite

        # Guard nonfinite post_state before writing to buffer
        safe_post = jnp.where(nonfinite[:, None], pre_state, post_state)
        tr = {
            "s": pre_state,
            "s1": safe_post,
            "a": applied_action,
            "prev_a": prev_action_before,
            "song_step": cur_step,
            "was_pressed": was_pressed_before,
            "done": done,
        }
        buf = rb.add(carry["buf"], tr)

        # Update running normalizers from real transitions (fused single-reduction)
        robot_in = jnp.concatenate([q_r, dq_r, x_tip_pre, applied_action], axis=-1)
        key_feat = nets.build_key_features(
            p_pre, v_pre, x_tip_pre, x_tip_post, consts["key_press_pos"], consts["key_is_black"]
        )
        wm_b = {
            "robot_norm": nets.rn_update_fused(carry["wm_b"]["robot_norm"], robot_in),
            "key_norm": nets.rn_update_fused(carry["wm_b"]["key_norm"], key_feat),
        }

        obs_t = jnp.concatenate([pre_state, prev_action_before, goal_t], axis=-1)
        if c.policy_arch == "encdec":
            proprio_t = jnp.concatenate([pre_state, prev_action_before], axis=-1)
            pi_b = {
                "proprio_norm": nets.rn_update_fused(carry["pi_b"]["proprio_norm"], proprio_t),
                "goal_norm": nets.rn_update_fused(carry["pi_b"]["goal_norm"], goal_t),
            }
        else:
            pi_b = {
                "obs_norm": nets.rn_update_fused(carry["pi_b"]["obs_norm"], obs_t),
            }
        critic_b = {
            "obs_norm": nets.rn_update_fused(carry["critic_b"]["obs_norm"], obs_t),
        }

        # Pure-JAX masked auto-reset (no extra Warp call needed since x_tip at q_home is exact constant!)
        d1 = done[:, None]
        new_song_steps = self._sample_reset_song_steps(k_rst, N)
        env_next = {
            "qpos": jnp.where(d1, consts["q_home"][None], qpos1),
            "qvel": jnp.where(d1, 0.0, qvel1),
            "warm": jnp.where(d1, 0.0, warm1),
            "x_tip": jnp.where(d1, consts["x_tip_home"][None], x_tip1),
            "prev_action": jnp.where(d1, 0.0, applied_action),
            "song_step": jnp.where(done, new_song_steps, song_step1),
            "ep_step": jnp.where(done, 0, ep_step1),
            "was_pressed": jnp.where(d1, False, was_pressed1),
        }

        stats = {
            "rollout_r": jnp.mean(rew),
            "rollout_max_p": jnp.max(p_post),
            "rollout_pressed": jnp.mean(jnp.sum((p_post > c.key_press_threshold).astype(F32), axis=-1)),
            "rollout_nonfinite": jnp.sum(nonfinite.astype(F32)),
        }
        carry_next = {
            **carry,
            "env": env_next,
            "buf": buf,
            "wm_b": wm_b,
            "pi_b": pi_b,
            "critic_b": critic_b,
            "sim_steps": carry["sim_steps"] + float(N),
        }
        return carry_next, stats

    def collect_policy_step(self, consts: dict[str, Any], carry: dict[str, Any], key: jax.Array):
        c = self.cfg
        env = carry["env"]
        pre_state = self.phys.extract_state(env["qpos"], env["qvel"], env["x_tip"])
        cur_step = jnp.clip(env["song_step"], 0, self.song_len - 1)
        goal_t = consts["song"]["goal_table"][cur_step]
        raw_action = nets.pi_apply(
            carry["pi"],
            carry["pi_b"],
            pre_state,
            env["prev_action"],
            goal_t,
            arch=c.policy_arch,
            act_name=c.pi_act,
        )
        return self._collect_step_with_raw_action(consts, carry, raw_action, key)

    # ------------------------------------------------------------------
    # 2. Split World Model K-step Autoregressive Update
    # ------------------------------------------------------------------

    def wm_loss(
        self,
        wm_params: dict[str, Any],
        wm_bufs: dict[str, Any],
        consts: dict[str, Any],
        w: dict[str, jnp.ndarray],
    ) -> tuple[jnp.ndarray, dict[str, jnp.ndarray]]:
        c = self.cfg
        K = c.K
        s_init = w["s"][:, 0]  # (B, 322)
        s_prev_true_seq = jnp.swapaxes(w["s"], 0, 1)  # (K, B, 322)
        s_true_seq = jnp.swapaxes(w["s1"], 0, 1)  # (K, B, 322)
        a_seq = jnp.swapaxes(w["a"], 0, 1)  # (K, B, 56)
        mask_seq = jnp.swapaxes(w["mask"], 0, 1)  # (K, B)

        inv_s_p = 1.0 / c.wm_sigma_p_key
        inv_s_tip = 1.0 / c.wm_sigma_x_tip
        inv_s_q = 1.0 / c.wm_sigma_q_robot
        inv_s_v = 1.0 / c.wm_sigma_v_key
        inv_s_dq = 1.0 / c.wm_sigma_dq_robot

        def step_fn(s_pred, xs):
            a_k, s_prev_t, s_true_k, m_k = xs
            s_next = nets.wm_step(
                wm_params,
                wm_bufs,
                s_pred,
                a_k,
                consts["key_press_pos"],
                consts["key_is_black"],
                consts["robot_out_scale"],
                consts["key_out_scale"],
                act_name=c.wm_act,
            )
            qp, dqp, tp, pp, vp = nets.unpack_state(s_next)
            qt, dqt, tt, pt, vt = nets.unpack_state(s_true_k)
            _, _, _, p_prev_t, _ = nets.unpack_state(s_prev_t)

            err_p_sq = jnp.square((pp - pt) * inv_s_p)  # (B, 88)
            err_v_sq = jnp.square((vp - vt) * inv_s_v)  # (B, 88)

            m_b = m_k[:, None]
            if c.active_key_boost > 0.0:
                active = ((pt > 0.02) | (p_prev_t > 0.02) | (jnp.abs(vt) > 0.05)).astype(F32)
                key_w = (1.0 + float(c.active_key_boost) * active) * m_b
            else:
                key_w = m_b

            denom = jnp.maximum(jnp.mean(m_k), 1e-4)
            lp = jnp.mean(err_p_sq * key_w) / denom
            lp_raw = jnp.mean(err_p_sq * m_b) / denom
            lv = jnp.mean(err_v_sq * key_w) / denom
            ltip = jnp.mean(jnp.square((tp - tt) * inv_s_tip) * m_b) / denom
            lq = jnp.mean(jnp.square((qp - qt) * inv_s_q) * m_b) / denom
            ldq = jnp.mean(jnp.square((dqp - dqt) * inv_s_dq) * m_b) / denom
            return s_next, (lp, lp_raw, ltip, lq, lv, ldq)

        step_fn = jax.checkpoint(step_fn, policy=jax.checkpoint_policies.dots_with_no_batch_dims_saveable)
        _, (lp_s, lpr_s, ltip_s, lq_s, lv_s, ldq_s) = jax.lax.scan(
            step_fn, s_init, (a_seq, s_prev_true_seq, s_true_seq, mask_seq), unroll=1
        )
        loss_p = jnp.mean(lp_s)
        loss_p_raw = jnp.mean(lpr_s)
        loss_tip = jnp.mean(ltip_s)
        loss_q = jnp.mean(lq_s)
        loss_v = jnp.mean(lv_s)
        loss_dq = jnp.mean(ldq_s)

        total = (
            c.wm_w_p_key * loss_p
            + c.wm_w_x_tip * loss_tip
            + c.wm_w_q_robot * loss_q
            + c.wm_w_v_key * loss_v
            + c.wm_w_dq_robot * loss_dq
        )
        aux = {
            "wm_loss": total,
            "wm_mse_p_key": loss_p_raw,
            "wm_mse_x_tip": loss_tip,
            "wm_mse_q_robot": loss_q,
            "wm_mse_v_key": loss_v,
            "wm_mse_dq_robot": loss_dq,
        }
        return total, aux

    def wm_update_step(self, consts: dict[str, Any], carry: dict[str, Any], key: jax.Array):
        c = self.cfg
        w = rb.sample_windows(carry["buf"], key, c.wm_batch, c.K)
        (loss, aux), grads = jax.value_and_grad(self.wm_loss, has_aux=True)(
            carry["wm"], carry["wm_b"], consts, w
        )
        grads, gn = optim.clip_by_global_norm(grads, c.wm_grad_clip)
        finite = jnp.isfinite(gn)
        grads = jax.tree.map(lambda g: jnp.where(finite, g, 0.0), grads)
        wm, opt_wm = optim.step(
            carry["wm"],
            grads,
            carry["opt_wm"],
            self.wm_mask,
            c.wm_lr,
            betas=(0.9, 0.999),
            weight_decay=c.wm_weight_decay,
            ok=finite,
        )
        return {**carry, "wm": wm, "opt_wm": opt_wm}, {**aux, "wm_gn": gn}

    # ------------------------------------------------------------------
    # 3. H=32 BPTT Policy Imagination + 4. TD(lambda) Critic Regression
    # ------------------------------------------------------------------

    def imagine(
        self,
        pi_params: dict[str, Any],
        pi_bufs: dict[str, Any],
        wm_params: dict[str, Any],
        wm_bufs: dict[str, Any],
        critic_params: dict[str, Any],
        critic_bufs: dict[str, Any],
        consts: dict[str, Any],
        starts: dict[str, jnp.ndarray],
        w_tip: jnp.ndarray,
    ) -> tuple[jnp.ndarray, dict[str, Any]]:
        c = self.cfg
        H = c.H
        alpha = float(c.action_ema)
        song = consts["song"]

        s0 = starts["s"]  # (B, 322)
        pa0 = starts["prev_a"]  # (B, 56)
        step0 = starts["song_step"]  # (B,)
        wp0 = starts["was_pressed"]  # (B, 88)

        # Hoist ALL H+1 song steps & 1376-D score lookahead goals outside the H-step BPTT scan!
        F_all = jnp.clip(step0[None, :] + jnp.arange(H + 1, dtype=jnp.int32)[:, None], 0, self.song_len - 1)  # (H+1, B)
        G_all = song["goal_table"][F_all]  # (H+1, B, 1376)
        G_steps = G_all[:H]  # (H, B, 1376)
        G_H = G_all[H]  # (B, 1376)

        if c.policy_arch == "encdec":
            # XMimic hoisted goal encoding: ONE batched bf16 GEMM over (H, B, 1376)!
            Z_steps = nets.pi_encode(pi_params, pi_bufs, G_steps, act_name=c.pi_act)
        else:
            Z_steps = jnp.zeros((H, s0.shape[0], 1), dtype=F32)

        # Pre-gather all H-step reward targets outside the scan
        due_seq = song["due_keys"][F_all[:H]]
        held_seq = song["held_keys"][F_all[:H]]
        onset_seq = song["note_onset"][F_all[:H]]
        tip_act_seq = song["tip_active"][F_all[:H]]
        tip_pos_seq = song["tip_target_pos"][F_all[:H]]
        gclip_k = jnp.asarray(c.pi_gclip, dtype=F32)

        def imag_step(loop_carry, xs):
            state, prev_a, was_p = loop_carry
            g_h, z_h, due_h, held_h, onset_h, ta_h, tp_h = xs
            if c.pi_gclip > 0.0:
                state, prev_a = _gclip((state, prev_a), gclip_k)

            raw_a = nets.pi_apply(
                pi_params,
                pi_bufs,
                state,
                prev_a,
                g_h,
                arch=c.policy_arch,
                act_name=c.pi_act,
                z=z_h if c.policy_arch == "encdec" else None,
            )
            action = alpha * raw_a + (1.0 - alpha) * prev_a
            next_state = nets.wm_step(
                wm_params,
                wm_bufs,
                state,
                action,
                consts["key_press_pos"],
                consts["key_is_black"],
                consts["robot_out_scale"],
                consts["key_out_scale"],
                act_name=c.wm_act,
            )
            _, _, x_tip_next, p_next, v_next = nets.unpack_state(next_state)
            r_h, comp = compute_virtuoso_reward(
                p_key=p_next,
                v_key=v_next,
                x_tip=x_tip_next,
                action=action,
                prev_action=prev_a,
                due_keys=due_h,
                held_keys=held_h,
                tip_active=ta_h,
                tip_target_pos=tp_h,
                was_pressed_mask=was_p,
                w_missed=c.missed_key_weight,
                w_wrong=c.wrong_key_weight,
                w_bounce=c.key_bounce_weight,
                w_restrike=c.restrike_weight,
                w_tip=w_tip,
                w_xy_tip=c.xy_tip_weight,
                w_rate=c.action_rate_weight,
                w_jitter=c.action_jitter_weight,
                soft_restrike=True,
            )
            was_p_next = update_was_pressed(
                was_p, p_next, onset_h, threshold=c.key_press_threshold, due_keys=due_h
            )
            obs_h_det = sg(jnp.concatenate([state, prev_a, g_h], axis=-1))
            comp_means = {k: sg(jnp.mean(v)) for k, v in comp.items()}
            return (next_state, action, was_p_next), (r_h, obs_h_det, comp_means)

        if c.imag_remat == "dots":
            imag_step = jax.checkpoint(imag_step, policy=jax.checkpoint_policies.dots_with_no_batch_dims_saveable)
        elif c.imag_remat == "full":
            imag_step = jax.checkpoint(imag_step)

        (s_H, pa_H, _), (rews, obs_H_seq, comp_seq) = jax.lax.scan(
            imag_step,
            (s0, pa0, wp0),
            (G_steps, Z_steps, due_seq, held_seq, onset_seq, tip_act_seq, tip_pos_seq),
            unroll=1,
        )

        # Terminal bootstrap value (gradients flow through s_H and pa_H into policy!)
        obs_H = jnp.concatenate([s_H, pa_H, G_H], axis=-1)
        v_H = nets.critic_apply(critic_params, critic_bufs, obs_H, act_name=c.critic_act)

        disc = (c.gamma ** jnp.arange(H, dtype=F32))[:, None]  # (H, 1)
        ret = jnp.sum(disc * rews, axis=0) + (c.gamma ** H) * v_H
        loss = -jnp.mean(ret)

        obs_all = jnp.concatenate([obs_H_seq, sg(obs_H)[None]], axis=0)  # (H+1, B, 1754)
        aux = {
            "obs_all": obs_all,
            "rews": sg(rews),
            "policy_return": sg(jnp.mean(ret)),
            "imagined_step_r": sg(jnp.mean(rews)),
            "v_H": sg(jnp.mean(v_H)),
            "comp": {k: jnp.mean(v) for k, v in comp_seq.items()},
        }
        return loss, aux

    def policy_and_critic_update(self, consts: dict[str, Any], carry: dict[str, Any], key: jax.Array):
        c = self.cfg
        H = c.H
        k_s, k_c = jax.random.split(key)
        starts = rb.sample_starts(
            carry["buf"], k_s, c.policy_batch, self.song_len, H, endpoint_frac=c.endpoint_start_frac
        )
        w_tip = self._tip_weight_at(carry["it"])
        pi_lr = self._policy_lr_at(carry["it"])

        (loss, aux), grads = jax.value_and_grad(self.imagine, has_aux=True)(
            carry["pi"],
            carry["pi_b"],
            carry["wm"],
            carry["wm_b"],
            carry["critic"],
            carry["critic_b"],
            consts,
            starts,
            w_tip,
        )
        grads = optim.clip_by_value(grads, c.policy_elem_grad_clip)
        grads, gn = optim.clip_by_global_norm(grads, c.policy_grad_clip)
        finite = jnp.isfinite(gn)
        grads = jax.tree.map(lambda g: jnp.where(finite, g, 0.0), grads)

        pi, opt_pi = optim.step(
            carry["pi"],
            grads,
            carry["opt_pi"],
            self.pi_mask,
            pi_lr,
            betas=(0.9, c.policy_beta2),
            ok=finite,
        )
        if c.pi_ema > 0.0:
            avg = optim.ema(carry["avg"], (pi, carry["pi_b"]), c.pi_ema, carry["avg_n"] == 0)
        else:
            avg = (pi, carry["pi_b"])

        # Detached TD(lambda=0.95) critic targets
        obs_all = aux["obs_all"]  # (H+1, B, 1754)
        rews = aux["rews"]  # (H, B)
        v_all = nets.critic_apply(
            carry["critic"],
            carry["critic_b"],
            obs_all.reshape((-1, OBS_DIM)),
            act_name=c.critic_act,
        ).reshape((H + 1, c.policy_batch))

        def td_lam_step(g_next, xs):
            r_h, v_next = xs
            g = r_h + c.gamma * ((1.0 - c.lam) * v_next + c.lam * g_next)
            return g, g

        _, td_rev = jax.lax.scan(
            td_lam_step,
            v_all[H],
            (rews[::-1], v_all[1:][::-1]),
            unroll=1,
        )
        td_targets = td_rev[::-1]  # (H, B)

        X_flat = obs_all[:H].reshape((-1, OBS_DIM))
        Y_flat = td_targets.reshape((-1,))
        n_tot = X_flat.shape[0]
        mb = n_tot // c.critic_minibatches

        perm_keys = jax.random.split(k_c, c.critic_epochs)
        perms = jnp.concatenate(
            [
                jax.random.permutation(pk, n_tot)[: mb * c.critic_minibatches].reshape((c.critic_minibatches, mb))
                for pk in perm_keys
            ],
            axis=0,
        )

        def critic_mb_step(vc, idx):
            params, opt_v = vc
            xb, yb = X_flat[idx], Y_flat[idx]
            cl, cg = jax.value_and_grad(
                lambda p: _huber_loss(
                    nets.critic_apply(p, carry["critic_b"], xb, act_name=c.critic_act),
                    yb,
                    delta=c.critic_huber_delta,
                )
            )(params)
            cg, cgn = optim.clip_by_global_norm(cg, c.critic_grad_clip)
            ok_c = jnp.isfinite(cgn)
            cg = jax.tree.map(lambda g: jnp.where(ok_c, g, 0.0), cg)
            params, opt_v = optim.step(
                params, cg, opt_v, self.critic_mask, c.critic_lr, betas=(0.9, 0.999), ok=ok_c
            )
            return (params, opt_v), (cl, cgn)

        (critic, opt_v), (v_losses, v_gns) = jax.lax.scan(
            critic_mb_step, (carry["critic"], carry["opt_v"]), perms
        )

        stats = {
            "policy_return": aux["policy_return"],
            "imag_r": aux["imagined_step_r"],
            "v_H": aux["v_H"],
            "pi_gn": gn,
            "pi_lr": pi_lr,
            "w_tip": w_tip,
            "v_loss": jnp.mean(v_losses),
            "v_gn": jnp.mean(v_gns),
            "td_mean": jnp.mean(td_targets),
            "imag_missed": aux["comp"]["missed_key"],
            "imag_wrong": aux["comp"]["wrong_key"],
            "imag_tip": aux["comp"]["fingertip_tracking"],
        }
        carry_next = {
            **carry,
            "pi": pi,
            "opt_pi": opt_pi,
            "avg": avg,
            "avg_n": carry["avg_n"] + 1,
            "critic": critic,
            "opt_v": opt_v,
            "nonfinite": carry["nonfinite"] + (~finite).astype(jnp.int32),
        }
        return carry_next, stats

    # ------------------------------------------------------------------
    # Compiled XLA Programs: Warmup, Training Chunk, and Real-Sim Evaluator
    # ------------------------------------------------------------------

    def make_warmup(self):
        """Compile Phase 1 (contact-inducing collection) + Phase 2 (WM warmup updates)."""
        c = self.cfg
        N = c.num_envs
        if c.resume_ckpt:
            # When resuming a trained policy, collect 80% on-policy + 20% exploration so WM fits policy manifold immediately
            n_press = int(0.10 * N)
            n_rand = int(0.10 * N)
        else:
            n_press = int(0.45 * N)
            n_rand = int(0.35 * N)
        pol_start = n_press + n_rand

        @partial(jax.jit, donate_argnums=(1,))
        def warmup_fn(consts: dict[str, Any], carry: dict[str, Any]):
            key, k_ph, k_fr, k_col, k_wm = jax.random.split(carry["key"], 5)
            carry = {**carry, "key": key}
            env_phase = jax.random.uniform(k_ph, (N, 1), minval=0.0, maxval=2.0 * np.pi, dtype=F32)
            env_freq = jax.random.uniform(k_fr, (N, 1), minval=0.15, maxval=0.5, dtype=F32)
            ou0 = jnp.zeros((N, ACTION_DIM), dtype=F32)

            idx_arr = jnp.arange(N)
            is_press = idx_arr < n_press
            is_pol = idx_arr >= pol_start

            def collect_body(loop_st, step_k):
                cr, ou = loop_st
                step_i, k_step = step_k
                k_ou, k_env = jax.random.split(k_step)
                ou = 0.8 * ou + 0.45 * jax.random.normal(k_ou, ou.shape, dtype=F32)
                raw = jnp.clip(ou, -1.0, 1.0)

                # Cohort 1: downward key-pressing sweeps across white AND black keys + finger tapping
                wave = jnp.sin(env_phase + step_i.astype(F32) * env_freq)  # (N, 1)
                press_act = raw
                press_act = press_act.at[:, 44].set(
                    jnp.clip(-0.15 + 0.35 * jnp.sin(env_phase[:, 0] * 1.7 + step_i.astype(F32) * 0.13), -1.0, 1.0)
                )  # L dx (sweeps white + recessed black keys)
                press_act = press_act.at[:, 50].set(
                    jnp.clip(-0.15 + 0.35 * jnp.cos(env_phase[:, 0] * 1.7 + step_i.astype(F32) * 0.13), -1.0, 1.0)
                )  # R dx (sweeps white + recessed black keys)
                press_act = press_act.at[:, 46].set(jnp.clip(-0.35 + 0.25 * wave[:, 0], -1.0, 1.0))  # L dz
                press_act = press_act.at[:, 52].set(jnp.clip(-0.35 - 0.25 * wave[:, 0], -1.0, 1.0))  # R dz
                press_act = press_act.at[:, 45].set(
                    jnp.clip(0.45 * jnp.cos(env_phase[:, 0] + step_i.astype(F32) * 0.1), -1.0, 1.0)
                )  # L dy
                press_act = press_act.at[:, 51].set(
                    jnp.clip(0.45 * jnp.sin(env_phase[:, 0] + step_i.astype(F32) * 0.1), -1.0, 1.0)
                )  # R dy
                press_act = press_act.at[:, ACT_FINGERS].set(
                    jnp.clip(0.5 * raw[:, ACT_FINGERS] + 0.35 * wave, -1.0, 1.0)
                )

                # Cohort 3: initial policy
                env = cr["env"]
                pre_s = self.phys.extract_state(env["qpos"], env["qvel"], env["x_tip"])
                cur_step = jnp.clip(env["song_step"], 0, self.song_len - 1)
                g_t = consts["song"]["goal_table"][cur_step]
                pol_act = nets.pi_apply(
                    cr["pi"], cr["pi_b"], pre_s, env["prev_action"], g_t, arch=c.policy_arch, act_name=c.pi_act
                )

                raw_final = jnp.where(is_press[:, None], press_act, jnp.where(is_pol[:, None], pol_act, raw))
                cr, cst = self._collect_step_with_raw_action(consts, cr, raw_final, k_env)
                return (cr, ou), cst

            (carry, _), cstats = jax.lax.scan(
                collect_body,
                (carry, ou0),
                (jnp.arange(c.warmup_collect_steps, dtype=jnp.int32), jax.random.split(k_col, c.warmup_collect_steps)),
            )

            carry, wstats = jax.lax.scan(
                lambda cr, k: self.wm_update_step(consts, cr, k),
                carry,
                jax.random.split(k_wm, c.warmup_wm_updates),
            )
            out_stats = {
                "warmup_rollout_r": jnp.mean(cstats["rollout_r"]),
                "warmup_max_p": jnp.max(cstats["rollout_max_p"]),
                "warmup_pressed": jnp.mean(cstats["rollout_pressed"]),
                "warmup_wm_start": wstats["wm_loss"][0],
                "warmup_wm_end": wstats["wm_loss"][-1],
                "warmup_wm_p_key": wstats["wm_mse_p_key"][-1],
                "warmup_wm_x_tip": wstats["wm_mse_x_tip"][-1],
            }
            return carry, out_stats

        return warmup_fn

    def iteration(self, consts: dict[str, Any], carry: dict[str, Any], _):
        """One complete XMimic iteration: collect -> WM updates -> BPTT policy + TD(lam) critic."""
        c = self.cfg
        key, k_c, k_w, k_p = jax.random.split(carry["key"], 4)
        carry = {**carry, "key": key}

        carry, cstats = jax.lax.scan(
            lambda cr, k: self.collect_policy_step(consts, cr, k),
            carry,
            jax.random.split(k_c, c.rollout_steps),
        )
        carry, wstats = jax.lax.scan(
            lambda cr, k: self.wm_update_step(consts, cr, k),
            carry,
            jax.random.split(k_w, c.wm_updates),
        )
        carry, pstats = self.policy_and_critic_update(consts, carry, k_p)

        stats = {
            "it": carry["it"].astype(F32) + 1.0,
            "sim_steps": carry["sim_steps"],
            "nonfinite": carry["nonfinite"].astype(F32),
            "rollout_r": jnp.mean(cstats["rollout_r"]),
            "rollout_max_p": jnp.max(cstats["rollout_max_p"]),
            "rollout_pressed": jnp.mean(cstats["rollout_pressed"]),
            "wm_loss": wstats["wm_loss"][-1],
            "wm_mse_p_key": wstats["wm_mse_p_key"][-1],
            "wm_mse_x_tip": wstats["wm_mse_x_tip"][-1],
            "wm_mse_q_robot": wstats["wm_mse_q_robot"][-1],
            "wm_gn": wstats["wm_gn"][-1],
            **pstats,
        }
        return {**carry, "it": carry["it"] + 1}, stats

    def make_chunk(self, chunk_size: int):
        """Compile `chunk_size` full training iterations into ONE donated-buffer XLA program."""

        @partial(jax.jit, donate_argnums=(1,))
        def chunk_fn(consts: dict[str, Any], carry: dict[str, Any]):
            carry, st = jax.lax.scan(partial(self.iteration, consts), carry, None, length=chunk_size)
            # Fresh copies of averaged & live policies so host can evaluate/save cleanly
            avg_copy = jax.tree.map(jnp.copy, carry["avg"])
            live_copy = jax.tree.map(jnp.copy, (carry["pi"], carry["pi_b"]))
            return carry, st, avg_copy, live_copy

        return chunk_fn

    def make_evaluator(self):
        """Compile deterministic full-song (T=393) real MuJoCo Warp evaluator (`ThinPianoPhysics`, 1 world)."""
        c = self.cfg
        T = self.song_len
        alpha = float(c.action_ema)

        @jax.jit
        def eval_fn(consts: dict[str, Any], pi_pair: tuple[dict[str, Any], dict[str, Any]]):
            pi_params, pi_bufs = pi_pair
            song = consts["song"]
            qpos0 = consts["q_home"][None]  # (1, 146)
            qvel0 = jnp.zeros((1, TOTAL_DOFS), dtype=F32)
            warm0 = jnp.zeros((1, TOTAL_DOFS), dtype=F32)
            x_tip0 = consts["x_tip_home"][None]  # (1, 30)
            prev_a0 = jnp.zeros((1, ACTION_DIM), dtype=F32)
            was_p0 = jnp.zeros((1, NUM_KEYS), dtype=jnp.bool_)

            def eval_step(st, t_idx):
                qpos, qvel, warm, x_tip, prev_a, was_p = st
                state = self.eval_phys.extract_state(qpos, qvel, x_tip)
                goal_t = song["goal_table"][t_idx][None]  # (1, 1376)
                raw_a = nets.pi_apply(
                    pi_params,
                    pi_bufs,
                    state,
                    prev_a,
                    goal_t,
                    arch=c.policy_arch,
                    act_name=c.pi_act,
                    mm_out_bf16=False,  # FP32 matmul outputs in evaluation (XMimic convention)
                )
                applied_a = jnp.clip(alpha * jnp.clip(raw_a, -1.0, 1.0) + (1.0 - alpha) * prev_a, -1.0, 1.0)
                qpos1, qvel1, warm1, x_tip1 = self.eval_phys.step(
                    qpos,
                    qvel,
                    warm,
                    applied_a,
                    wrist_pos_scale=c.wrist_pos_scale,
                    wrist_rot_scale=c.wrist_rot_scale,
                )
                post_state = self.eval_phys.extract_state(qpos1, qvel1, x_tip1)
                _, _, x_tip_post, p_post, v_post = nets.unpack_state(post_state)

                rew, _ = compute_virtuoso_reward(
                    p_key=p_post,
                    v_key=v_post,
                    x_tip=x_tip_post,
                    action=applied_a,
                    prev_action=prev_a,
                    due_keys=song["due_keys"][t_idx][None],
                    held_keys=song["held_keys"][t_idx][None],
                    tip_active=song["tip_active"][t_idx][None],
                    tip_target_pos=song["tip_target_pos"][t_idx][None],
                    was_pressed_mask=was_p,
                    w_missed=c.missed_key_weight,
                    w_wrong=c.wrong_key_weight,
                    w_bounce=c.key_bounce_weight,
                    w_restrike=c.restrike_weight,
                    w_tip=-0.2,  # canonical Virtuoso eval reward
                    w_xy_tip=0.0,
                    w_rate=c.action_rate_weight,
                    w_jitter=c.action_jitter_weight,
                    soft_restrike=False,
                )
                was_p1 = update_was_pressed(
                    was_p,
                    p_post,
                    song["note_onset"][t_idx][None],
                    threshold=c.key_press_threshold,
                    due_keys=song["due_keys"][t_idx][None],
                )
                return (qpos1, qvel1, warm1, x_tip1, applied_a, was_p1), (p_post[0], rew[0])

            _, (p_key_traj, rews) = jax.lax.scan(
                eval_step,
                (qpos0, qvel0, warm0, x_tip0, prev_a0, was_p0),
                jnp.arange(T, dtype=jnp.int32),
            )
            return p_key_traj, jnp.sum(rews)

        return eval_fn

    def evaluate_policy_pair(
        self,
        eval_fn,
        consts: dict[str, Any],
        pi_pair: tuple[dict[str, Any], dict[str, Any]],
    ) -> dict[str, Any]:
        """Run compiled real-sim evaluation and compute exact apples-to-apples Note F1."""
        p_key_traj, total_rew = eval_fn(consts, pi_pair)
        p_np = np.asarray(jax.device_get(p_key_traj), dtype=np.float32)
        rew_f = float(jax.device_get(total_rew))
        f1_dict = compute_note_f1(
            p_np,
            self.song_summary["due_keys_np"],
            threshold=self.cfg.key_press_threshold,
        )
        return {
            "eval_f1": f1_dict["f1"],
            "eval_precision": f1_dict["precision"],
            "eval_recall": f1_dict["recall"],
            "eval_onset_f1": f1_dict["onset_f1"],
            "eval_onset_precision": f1_dict["onset_precision"],
            "eval_onset_recall": f1_dict["onset_recall"],
            "eval_tp": f1_dict["tp"],
            "eval_fp": f1_dict["fp"],
            "eval_fn": f1_dict["fn"],
            "eval_reward": rew_f,
            "eval_mean_reward": rew_f / max(1, self.song_len),
            "eval_max_p_key": float(p_np.max()),
            "per_key_recall": f1_dict["per_key_recall"],
        }
