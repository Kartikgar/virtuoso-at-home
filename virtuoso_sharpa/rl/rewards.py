"""Exact differentiable 7-term Virtuoso reward function for BPTT and real rollouts.

Implements all seven reward terms from Virtuoso ("Sim-to-Real Piano Playing by
Practicing in a Differentiable World Model", Rashid et al., 2026) using 100%
differentiable, NaN-safe PyTorch operations:

1. Missed key        (w = -1.0): sum_{due} ((1 - p_j)^2 + 2 * relu(1.03 - p_j))
2. Wrong key         (w = -1.0): sum_{other} (p_j^2 + 0.5 * relu(p_j - 0.3))
3. Key bounce        (w = -0.5): sum_{held} relu(-v_j)
4. Restrike          (w = -1.0): sum_{lifted_mid_note} relu(v_j)
5. Fingertip track   (w = -0.2): sum_{active_f} huber(sqrt(||x_f - x_f*||^2 + 1e-8), delta=0.01)
6. Action rate       (w = -0.05): sum((action - prev_action)^2)
7. Action jitter     (w = -0.3): sum(huber(action - prev_action, delta=0.02))
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import torch
import torch.nn.functional as F

try:
    from virtuoso_sharpa.spec import NUM_FINGERTIPS, NUM_KEYS
except ImportError:
    NUM_KEYS = 88
    NUM_FINGERTIPS = 10


@dataclass(frozen=True)
class RewardWeights:
    """Exact Virtuoso reward weights."""

    missed_key: float = -1.0
    wrong_key: float = -1.0
    key_bounce: float = -0.5
    restrike: float = -1.0
    fingertip_tracking: float = -0.2
    action_rate: float = -0.05
    action_jitter: float = -0.3


DEFAULT_REWARD_WEIGHTS = RewardWeights()


def _huber_zero(x: torch.Tensor, delta: float) -> torch.Tensor:
    """Elementwise Huber loss around zero, smooth quadratic for |x| <= delta.

    Uses the standard PyTorch Huber definition:
        0.5 * x^2                     if |x| <= delta
        delta * (|x| - 0.5 * delta)   if |x| > delta

    Completely NaN-safe at ``x == 0`` (derivative is 0 in the quadratic region).
    """
    abs_x = x.abs()
    return torch.where(
        abs_x <= delta,
        0.5 * x * x,
        delta * (abs_x - 0.5 * delta),
    )


@torch.no_grad()
def update_was_pressed(
    was_pressed: torch.Tensor,
    p_key: torch.Tensor,
    note_onset: torch.Tensor,
    threshold: float = 0.5,
    due_keys: torch.Tensor | None = None,
) -> torch.Tensor:
    """Update mid-note key-pressed tracker across rollout steps.

    For each key ``j``:
    - On a note onset step (``note_onset[..., j] == True``), prior pressed history
      from any previous note is cleared before recording whether the key was
      already depressed on the onset step itself.
    - During a held note, once ``p_key >= threshold``, ``was_pressed`` remains
      ``True`` for the rest of that continuous note so lifting below ``0.5`` and
      re-pressing triggers the restrike penalty.

    Args:
        was_pressed: Boolean (or float 0/1) tensor of shape ``[B, 88]`` (or ``[88]``).
        p_key: Normalized key depressions of shape ``[B, 88]`` (or ``[88]``).
        note_onset: Boolean (or float 0/1) tensor of shape ``[B, 88]`` (or ``[88]``).
        threshold: Press activation threshold (default ``0.5``).
        due_keys: Optional ``[B, 88]`` float/bool mask; if provided, inactive keys
            are cleared to ``False``.

    Returns:
        Updated boolean tensor with the same shape as ``was_pressed``.
    """
    onset_mask = note_onset.to(device=p_key.device, dtype=torch.bool)
    prev = was_pressed.to(device=p_key.device, dtype=torch.bool) & (~onset_mask)
    pressed_now = p_key.detach() >= threshold
    updated = prev | pressed_now
    if due_keys is not None:
        updated = updated & (due_keys.to(device=p_key.device) > 0.5)
    return updated


def compute_virtuoso_reward(
    p_key: torch.Tensor,
    v_key: torch.Tensor,
    x_tip: torch.Tensor,
    action: torch.Tensor,
    prev_action: torch.Tensor,
    step_targets: Mapping[str, torch.Tensor],
    was_pressed_mask: torch.Tensor | None = None,
    weights: RewardWeights = DEFAULT_REWARD_WEIGHTS,
    soft_restrike: bool = False,
    restrike_sharpness: float = 30.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute exact differentiable 7-term Virtuoso reward.

    All operations are strictly differentiable PyTorch ops with zero NaN
    gradients (including at zero fingertip distance and zero action delta).

    Args:
        p_key: Normalized key depression ``[B, 88]`` (or ``[88]``).
        v_key: Key downward velocity (rad/s, positive pressing down) ``[B, 88]`` (or ``[88]``).
        x_tip: Fingertip world XYZ positions ``[B, 30]`` or ``[B, 10, 3]`` (or ``[30]`` / ``[10, 3]``).
        action: Current policy action ``[B, 56]`` (or ``[56]``).
        prev_action: Previous policy action ``[B, 56]`` (or ``[56]``).
        step_targets: Dict from ``SongData.get_step_targets(step_idx)`` containing
            ``due_keys``, ``held_keys``, ``fingertip_active``, ``fingertip_target_pos``.
        was_pressed_mask: Optional ``[B, 88]`` bool/float mask indicating keys
            already depressed earlier in the current continuous note.
        weights: Reward term weights (defaults to exact Virtuoso weights).
        soft_restrike: If True, smoothly gate ``(p_j < 0.5)`` with a steep sigmoid
            ``sigmoid(restrike_sharpness * (0.5 - p_key))``; if False (default),
            use the exact indicator ``(p_key < 0.5)``.
        restrike_sharpness: Slope for optional smooth restrike gate.

    Returns:
        Tuple ``(total_reward, components_dict)`` where ``total_reward`` has shape
        ``[B]`` (or scalar if unbatched) and ``components_dict`` maps each term name
        to its weighted reward tensor of matching shape.
    """
    unbatched = p_key.ndim == 1
    if unbatched:
        p_key = p_key.unsqueeze(0)
        v_key = v_key.unsqueeze(0)
        action = action.unsqueeze(0)
        prev_action = prev_action.unsqueeze(0)
        if x_tip.ndim == 1:
            x_tip = x_tip.unsqueeze(0)
        elif x_tip.ndim == 2 and x_tip.shape == (NUM_FINGERTIPS, 3):
            x_tip = x_tip.unsqueeze(0)
        if was_pressed_mask is not None and was_pressed_mask.ndim == 1:
            was_pressed_mask = was_pressed_mask.unsqueeze(0)

    bsz = p_key.shape[0]
    device = p_key.device
    dtype = p_key.dtype

    # Reshape fingertips to [B, 10, 3]
    if x_tip.ndim == 2:
        x_tip_3d = x_tip.reshape(bsz, NUM_FINGERTIPS, 3)
    elif x_tip.ndim == 3:
        x_tip_3d = x_tip
    else:
        raise ValueError(f"Expected x_tip shape [B, 30] or [B, 10, 3], got {tuple(x_tip.shape)}")

    due = step_targets["due_keys"].to(device=device, dtype=dtype)
    held = step_targets["held_keys"].to(device=device, dtype=dtype)
    tip_active = step_targets["fingertip_active"].to(device=device, dtype=dtype)
    tip_target = step_targets["fingertip_target_pos"].to(device=device, dtype=dtype)

    if due.ndim == 1:
        due = due.unsqueeze(0)
    if held.ndim == 1:
        held = held.unsqueeze(0)
    if tip_active.ndim == 1:
        tip_active = tip_active.unsqueeze(0)
    if tip_target.ndim == 2:
        tip_target = tip_target.unsqueeze(0)

    # 1. Missed key (w = -1.0): sum_{due} ((1 - p_j)^2 + 2 * relu(1.03 - p_j))
    missed_per_key = (1.0 - p_key).square() + 2.0 * F.relu(1.03 - p_key)
    r_missed = weights.missed_key * (due * missed_per_key).sum(dim=-1)

    # 2. Wrong key (w = -1.0): sum_{other} (p_j^2 + 0.5 * relu(p_j - 0.3))
    other = 1.0 - due
    wrong_per_key = p_key.square() + 0.5 * F.relu(p_key - 0.3)
    r_wrong = weights.wrong_key * (other * wrong_per_key).sum(dim=-1)

    # 3. Key bounce (w = -0.5): sum_{held} relu(-v_j)
    r_bounce = weights.key_bounce * (held * F.relu(-v_key)).sum(dim=-1)

    # 4. Restrike (w = -1.0): sum_{lifted_mid_note} relu(v_j)
    if was_pressed_mask is not None:
        was_p = was_pressed_mask.to(device=device, dtype=dtype)
        if soft_restrike:
            lifted_gate = torch.sigmoid(restrike_sharpness * (0.5 - p_key))
        else:
            lifted_gate = (p_key < 0.5).to(dtype=dtype)
        lifted_mid_note = due * held * was_p * lifted_gate
        r_restrike = weights.restrike * (lifted_mid_note * F.relu(v_key)).sum(dim=-1)
    else:
        r_restrike = torch.zeros((bsz,), device=device, dtype=dtype)

    # 5. Fingertip tracking (w = -0.2): sum_{active_f} huber(sqrt(||x_f - x_f*||^2 + 1e-8), delta=0.01)
    tip_diff = x_tip_3d - tip_target
    tip_dist = torch.sqrt((tip_diff * tip_diff).sum(dim=-1) + 1e-8)
    r_tip = weights.fingertip_tracking * (tip_active * _huber_zero(tip_dist, delta=0.01)).sum(dim=-1)

    # 6. Action rate (w = -0.05): sum((action - prev_action)^2)
    delta_a = action - prev_action
    r_rate = weights.action_rate * delta_a.square().sum(dim=-1)

    # 7. Action jitter (w = -0.3): sum(huber(action - prev_action, delta=0.02))
    r_jitter = weights.action_jitter * _huber_zero(delta_a, delta=0.02).sum(dim=-1)

    total_reward = r_missed + r_wrong + r_bounce + r_restrike + r_tip + r_rate + r_jitter

    components: dict[str, torch.Tensor] = {
        "missed_key": r_missed,
        "wrong_key": r_wrong,
        "key_bounce": r_bounce,
        "restrike": r_restrike,
        "fingertip_tracking": r_tip,
        "action_rate": r_rate,
        "action_jitter": r_jitter,
    }

    if unbatched:
        total_reward = total_reward.squeeze(0)
        components = {k: v.squeeze(0) for k, v in components.items()}

    return total_reward, components
