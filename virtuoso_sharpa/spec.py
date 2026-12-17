"""Shared tensor layouts, dimensions, and Virtuoso hyperparameters.

Single source of truth across environment, music/rewards, world model, policy,
and test modules.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, NamedTuple, Union

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]

# ---------------------------------------------------------------------------
# Core DoF & tensor dimensions
# ---------------------------------------------------------------------------
NUM_KEYS: int = 88
NUM_ARM_JOINTS_PER_SIDE: int = 7
NUM_ARM_JOINTS: int = 14
NUM_FINGER_JOINTS_PER_SIDE: int = 22
NUM_FINGER_JOINTS: int = 44
NUM_ROBOT_JOINTS: int = NUM_ARM_JOINTS + NUM_FINGER_JOINTS  # 58
TOTAL_DOFS: int = NUM_KEYS + NUM_ROBOT_JOINTS  # 146

NUM_FINGERTIPS_PER_SIDE: int = 5
NUM_FINGERTIPS: int = 10
TIP_POS_DIM: int = NUM_FINGERTIPS * 3  # 30

# Action layout [B, 56] in [-1, 1]:
#   [0:22]  left finger normalized targets
#   [22:44] right finger normalized targets
#   [44:50] left wrist target delta (dx, dy, dz, drx, dry, drz)
#   [50:56] right wrist target delta (dx, dy, dz, drx, dry, drz)
ACTION_DIM: int = 56
ACT_LEFT_FINGERS: slice = slice(0, 22)
ACT_RIGHT_FINGERS: slice = slice(22, 44)
ACT_FINGERS: slice = slice(0, 44)
ACT_LEFT_WRIST: slice = slice(44, 50)
ACT_RIGHT_WRIST: slice = slice(50, 56)
ACT_WRISTS: slice = slice(44, 56)

# MuJoCo qpos / qvel layout [146]:
#   [0:88]    piano keys (A0..C8)
#   [88:95]   left Tianji arm (7)
#   [95:117]  left Sharpa Wave hand (22)
#   [117:124] right Tianji arm (7)
#   [124:146] right Sharpa Wave hand (22)
QPOS_KEYS: slice = slice(0, 88)
QPOS_LEFT_ARM: slice = slice(88, 95)
QPOS_LEFT_HAND: slice = slice(95, 117)
QPOS_RIGHT_ARM: slice = slice(117, 124)
QPOS_RIGHT_HAND: slice = slice(124, 146)
QPOS_ROBOT: slice = slice(88, 146)

# Sub-slices inside q_robot [58] / dq_robot [58]:
ROBOT_LEFT_ARM: slice = slice(0, 7)
ROBOT_LEFT_HAND: slice = slice(7, 29)
ROBOT_RIGHT_ARM: slice = slice(29, 36)
ROBOT_RIGHT_HAND: slice = slice(36, 58)

# Flat state layout [B, 322]:
#   concat(q_robot[58], dq_robot[58], x_tip[30], p_key[88], v_key[88])
STATE_DIM: int = NUM_ROBOT_JOINTS + NUM_ROBOT_JOINTS + TIP_POS_DIM + NUM_KEYS + NUM_KEYS  # 322
STATE_Q_ROBOT: slice = slice(0, 58)
STATE_DQ_ROBOT: slice = slice(58, 116)
STATE_X_TIP: slice = slice(116, 146)
STATE_P_KEY: slice = slice(146, 234)
STATE_V_KEY: slice = slice(234, 322)
STATE_ROBOT_PART: slice = slice(0, 146)  # q_robot + dq_robot + x_tip
STATE_KEY_PART: slice = slice(146, 322)  # p_key + v_key

# Control & lookahead timing
CONTROL_HZ: int = 50
DT_CTRL: float = 1.0 / CONTROL_HZ  # 0.02 s
PHYSICS_SUBSTEPS: int = 5
DT_SIM: float = DT_CTRL / PHYSICS_SUBSTEPS  # 0.004 s

KEY_LOOKAHEAD_STEPS: int = 48  # 0.96 s
KEY_LOOKAHEAD_STRIDE: int = 4
KEY_LOOKAHEAD_FRAMES: int = KEY_LOOKAHEAD_STEPS // KEY_LOOKAHEAD_STRIDE  # 12
KEY_LOOKAHEAD_DIM: int = KEY_LOOKAHEAD_FRAMES * NUM_KEYS  # 1056

TIP_LOOKAHEAD_STEPS: int = 16  # 0.32 s
TIP_LOOKAHEAD_STRIDE: int = 2
TIP_LOOKAHEAD_FRAMES: int = TIP_LOOKAHEAD_STEPS // TIP_LOOKAHEAD_STRIDE  # 8
TIP_LOOKAHEAD_DIM: int = TIP_LOOKAHEAD_FRAMES * NUM_FINGERTIPS * 4  # 320: (active, x, y, z)

# Policy/Critic observation [B, 1754]:
#   concat(state[322], prev_action[56], key_lookahead[1056], tip_lookahead[320])
OBS_DIM: int = STATE_DIM + ACTION_DIM + KEY_LOOKAHEAD_DIM + TIP_LOOKAHEAD_DIM  # 1754
OBS_STATE: slice = slice(0, STATE_DIM)
OBS_PREV_ACTION: slice = slice(STATE_DIM, STATE_DIM + ACTION_DIM)
OBS_KEY_LOOKAHEAD: slice = slice(
    STATE_DIM + ACTION_DIM,
    STATE_DIM + ACTION_DIM + KEY_LOOKAHEAD_DIM,
)
OBS_TIP_LOOKAHEAD: slice = slice(
    STATE_DIM + ACTION_DIM + KEY_LOOKAHEAD_DIM,
    OBS_DIM,
)

# Canonical MuJoCo site names
FINGERTIP_SITE_NAMES: tuple[str, ...] = (
    "left_thumb_tip",
    "left_index_tip",
    "left_middle_tip",
    "left_ring_tip",
    "left_pinky_tip",
    "right_thumb_tip",
    "right_index_tip",
    "right_middle_tip",
    "right_ring_tip",
    "right_pinky_tip",
)

PALM_SITE_NAMES: tuple[str, ...] = (
    "left_palm",
    "right_palm",
)


@dataclass(frozen=True)
class StateSpec:
    """Convenience namespace bundling state/action/observation slices."""

    num_keys: int = NUM_KEYS
    num_arm_joints: int = NUM_ARM_JOINTS
    num_finger_joints: int = NUM_FINGER_JOINTS
    num_robot_joints: int = NUM_ROBOT_JOINTS
    total_dofs: int = TOTAL_DOFS
    num_fingertips: int = NUM_FINGERTIPS
    action_dim: int = ACTION_DIM
    state_dim: int = STATE_DIM
    obs_dim: int = OBS_DIM
    q_robot: slice = STATE_Q_ROBOT
    dq_robot: slice = STATE_DQ_ROBOT
    x_tip: slice = STATE_X_TIP
    p_key: slice = STATE_P_KEY
    v_key: slice = STATE_V_KEY
    robot_part: slice = STATE_ROBOT_PART
    key_part: slice = STATE_KEY_PART


class _UnpackedStateBase(NamedTuple):
    q_robot: Any
    dq_robot: Any
    x_tip: Any
    p_key: Any
    v_key: Any


class UnpackedState(_UnpackedStateBase):
    """Result of `unpack_state(state)`.

    Supports tuple unpacking (`q, dq, x_tip, p_key, v_key = unpack_state(s)`),
    attribute access (`u.p_key`), and dict-style key lookup (`u["p_key"]`).
    `x_tip` has shape `[..., 30]`; use `u.x_tip_xyz` for `[..., 10, 3]`.
    """

    def __getitem__(self, key: Union[int, slice, str]) -> Any:
        if isinstance(key, str):
            return getattr(self, key)
        return super().__getitem__(key)

    @property
    def x_tip_xyz(self) -> Any:
        return self.x_tip.reshape(*self.x_tip.shape[:-1], NUM_FINGERTIPS, 3)

    def as_dict(self) -> dict[str, Any]:
        return {
            "q_robot": self.q_robot,
            "dq_robot": self.dq_robot,
            "x_tip": self.x_tip,
            "p_key": self.p_key,
            "v_key": self.v_key,
        }


def pack_state(q_robot: Any, dq_robot: Any, x_tip: Any, p_key: Any, v_key: Any) -> Any:
    """Concatenate components into flat state `[..., 322]`.

    Accepts either `torch.Tensor` or `np.ndarray`. `x_tip` may be `[..., 30]`
    or `[..., 10, 3]`.
    """
    if x_tip.ndim >= 2 and x_tip.shape[-2:] == (NUM_FINGERTIPS, 3):
        x_tip = x_tip.reshape(*x_tip.shape[:-2], TIP_POS_DIM)
    if torch is not None and isinstance(q_robot, torch.Tensor):
        return torch.cat([q_robot, dq_robot, x_tip, p_key, v_key], dim=-1)
    return np.concatenate([q_robot, dq_robot, x_tip, p_key, v_key], axis=-1)


def unpack_state(state: Any) -> UnpackedState:
    """Slice flat state `[..., 322]` into `(q_robot, dq_robot, x_tip, p_key, v_key)`."""
    return UnpackedState(
        q_robot=state[..., STATE_Q_ROBOT],
        dq_robot=state[..., STATE_DQ_ROBOT],
        x_tip=state[..., STATE_X_TIP],
        p_key=state[..., STATE_P_KEY],
        v_key=state[..., STATE_V_KEY],
    )


def pack_obs(state: Any, prev_action: Any, key_lookahead: Any, tip_lookahead: Any) -> Any:
    """Concatenate policy/critic observation `[..., 1754]`."""
    if torch is not None and isinstance(state, torch.Tensor):
        return torch.cat([state, prev_action, key_lookahead, tip_lookahead], dim=-1)
    return np.concatenate([state, prev_action, key_lookahead, tip_lookahead], axis=-1)


@dataclass
class VirtuosoConfig:
    """Exact Virtuoso simulation, world-model, and BPTT RL hyperparameters."""

    # Imagination & world model rollouts
    H: int = 32
    K: int = 10
    gamma: float = 0.98
    lam: float = 0.95

    # Vectorized simulation & replay buffer
    num_envs: int = 2048
    buffer_steps: int = 1000
    max_episode_steps: int = 500  # 10 s at 50 Hz
    rollout_steps: int = 16

    # World model optimization
    wm_batch: int = 1536
    wm_updates: int = 4
    wm_warmup: int = 240
    wm_lr: float = 2e-4
    wm_weight_decay: float = 1e-4
    wm_grad_clip: float = 1.0

    # Policy & critic optimization
    policy_batch: int = 2048
    policy_lr: float = 2e-4
    policy_beta2: float = 0.95
    policy_elem_grad_clip: float = 0.1
    policy_grad_clip: float = 1.0
    critic_lr: float = 2e-4
    critic_grad_clip: float = 1.0

    # Action smoothing & exploration noise
    action_ema: float = 0.5
    noise_finger: float = 0.05
    noise_palm: float = 0.01

    # Wrist target displacement bounds around home poses (meters & radians)
    wrist_pos_scale: tuple[float, float, float] = (0.14, 0.42, 0.14)
    wrist_rot_scale: tuple[float, float, float] = (0.45, 0.45, 0.45)

    # Simulation timing
    control_hz: int = CONTROL_HZ
    dt_ctrl: float = DT_CTRL
    substeps: int = PHYSICS_SUBSTEPS
    dt_sim: float = DT_SIM

    # Evaluation & stopping
    target_f1: float = 0.85
    eval_interval: int = 25
    key_press_threshold: float = 0.5

    # World model loss weights & scales
    wm_sigma_p_key: float = 0.25
    wm_w_p_key: float = 4.0
    wm_sigma_x_tip: float = 0.003
    wm_w_x_tip: float = 2.0
    wm_sigma_q_robot: float = 0.02
    wm_w_q_robot: float = 1.0
    wm_sigma_v_key: float = 3.0
    wm_w_v_key: float = 0.5
    wm_sigma_dq_robot: float = 2.0
    wm_w_dq_robot: float = 0.25

    # Runtime
    device: str = "cuda:0"
    seed: int = 42
    xml_path: str = "assets/virtuoso_146dof.xml"
    metadata_path: str = "assets/scene_metadata.json"
