"""Exact differentiable 7-term Virtuoso reward function in JAX.

100% mathematical parity with `virtuoso_sharpa/rl/rewards.py`, plus support for
scaled fingertip tracking (and optional horizontal XY-only fingertip alignment
from wm-rl lessons #21-#29).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from .config import NUM_FINGERTIPS


def _huber_zero(x: jnp.ndarray, delta: float) -> jnp.ndarray:
    """Elementwise Huber loss around zero, NaN-safe at x == 0."""
    abs_x = jnp.abs(x)
    return jnp.where(abs_x <= delta, 0.5 * x * x, delta * (abs_x - 0.5 * delta))


def update_was_pressed(
    was_pressed: jnp.ndarray,
    p_key: jnp.ndarray,
    note_onset: jnp.ndarray,
    threshold: float = 0.5,
    due_keys: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """Update mid-note key-pressed tracker across steps (detached from gradients)."""
    prev = was_pressed & (~note_onset)
    pressed_now = jax.lax.stop_gradient(p_key) >= threshold
    updated = prev | pressed_now
    if due_keys is not None:
        updated = updated & (due_keys > 0.5)
    return updated


def compute_virtuoso_reward(
    p_key: jnp.ndarray,
    v_key: jnp.ndarray,
    x_tip: jnp.ndarray,
    action: jnp.ndarray,
    prev_action: jnp.ndarray,
    due_keys: jnp.ndarray,
    held_keys: jnp.ndarray,
    tip_active: jnp.ndarray,
    tip_target_pos: jnp.ndarray,
    was_pressed_mask: jnp.ndarray | None = None,
    *,
    w_missed: float = -1.0,
    w_wrong: float = -1.0,
    w_bounce: float = -0.5,
    w_restrike: float = -1.0,
    w_tip: float | jnp.ndarray = -30.0,
    w_xy_tip: float = 0.0,
    w_rate: float = -0.05,
    w_jitter: float = -0.3,
    soft_restrike: bool = False,
    restrike_sharpness: float = 30.0,
) -> tuple[jnp.ndarray, dict[str, jnp.ndarray]]:
    """Compute exact differentiable 7-term Virtuoso reward in JAX.

    Shapes:
        p_key, v_key, due_keys, held_keys: [..., 88]
        x_tip: [..., 30] or [..., 10, 3]
        action, prev_action: [..., 56]
        tip_active: [..., 10]
        tip_target_pos: [..., 10, 3]
        was_pressed_mask: [..., 88] bool or None
    """
    lead = p_key.shape[:-1]
    x_tip_3d = x_tip.reshape(lead + (NUM_FINGERTIPS, 3))

    # 1. Missed key: sum_{due} ((1 - p_j)^2 + 2 * relu(1.03 - p_j))
    missed_per_key = jnp.square(1.0 - p_key) + 2.0 * jax.nn.relu(1.03 - p_key)
    r_missed = w_missed * jnp.sum(due_keys * missed_per_key, axis=-1)

    # 2. Wrong key: sum_{other} (p_j^2 + 0.5 * relu(p_j - 0.3))
    other = 1.0 - due_keys
    wrong_per_key = jnp.square(p_key) + 0.5 * jax.nn.relu(p_key - 0.3)
    r_wrong = w_wrong * jnp.sum(other * wrong_per_key, axis=-1)

    # 3. Key bounce: sum_{held} relu(-v_j)
    r_bounce = w_bounce * jnp.sum(held_keys * jax.nn.relu(-v_key), axis=-1)

    # 4. Restrike: sum_{lifted_mid_note} relu(v_j)
    if was_pressed_mask is not None:
        was_p = was_pressed_mask.astype(p_key.dtype)
        if soft_restrike:
            lifted_gate = jax.nn.sigmoid(restrike_sharpness * (0.5 - p_key))
        else:
            lifted_gate = (p_key < 0.5).astype(p_key.dtype)
        lifted_mid_note = due_keys * held_keys * was_p * lifted_gate
        r_restrike = w_restrike * jnp.sum(lifted_mid_note * jax.nn.relu(v_key), axis=-1)
    else:
        r_restrike = jnp.zeros(lead, dtype=p_key.dtype)

    # 5. Fingertip tracking: sum_{active_f} huber(sqrt(||x_f - x_f*||^2 + 1e-8), delta=0.01)
    tip_diff = x_tip_3d - tip_target_pos
    tip_dist = jnp.sqrt(jnp.sum(tip_diff * tip_diff, axis=-1) + 1e-8)
    r_tip = w_tip * jnp.sum(tip_active * _huber_zero(tip_dist, delta=0.01), axis=-1)

    # Optional horizontal XY-only fingertip alignment (zero Z conflict when pressing keys)
    if w_xy_tip != 0.0:
        xy_diff = tip_diff[..., :2]
        xy_dist = jnp.sqrt(jnp.sum(xy_diff * xy_diff, axis=-1) + 1e-8)
        r_tip = r_tip + w_xy_tip * jnp.sum(tip_active * _huber_zero(xy_dist, delta=0.01), axis=-1)

    # 6. Action rate: sum((action - prev_action)^2)
    delta_a = action - prev_action
    r_rate = w_rate * jnp.sum(delta_a * delta_a, axis=-1)

    # 7. Action jitter: sum(huber(action - prev_action, delta=0.02))
    r_jitter = w_jitter * jnp.sum(_huber_zero(delta_a, delta=0.02), axis=-1)

    total = r_missed + r_wrong + r_bounce + r_restrike + r_tip + r_rate + r_jitter
    components = {
        "missed_key": r_missed,
        "wrong_key": r_wrong,
        "key_bounce": r_bounce,
        "restrike": r_restrike,
        "fingertip_tracking": r_tip,
        "action_rate": r_rate,
        "action_jitter": r_jitter,
    }
    return total, components
