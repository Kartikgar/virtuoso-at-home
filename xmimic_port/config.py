"""Configuration and shared tensor layout constants for the XMimic piano port."""

from __future__ import annotations

import argparse
import dataclasses

# ---------------------------------------------------------------------------
# Exact Virtuoso-Sharpa 146-DoF dimensions (matching virtuoso_sharpa/spec.py)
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
ACTION_DIM: int = 56
STATE_DIM: int = NUM_ROBOT_JOINTS * 2 + TIP_POS_DIM + NUM_KEYS * 2  # 322

CONTROL_HZ: int = 50
DT_CTRL: float = 1.0 / CONTROL_HZ  # 0.02 s
PHYSICS_SUBSTEPS: int = 5
DT_SIM: float = DT_CTRL / PHYSICS_SUBSTEPS  # 0.004 s

KEY_LOOKAHEAD_STEPS: int = 48
KEY_LOOKAHEAD_STRIDE: int = 4
KEY_LOOKAHEAD_FRAMES: int = KEY_LOOKAHEAD_STEPS // KEY_LOOKAHEAD_STRIDE  # 12
KEY_LOOKAHEAD_DIM: int = KEY_LOOKAHEAD_FRAMES * NUM_KEYS  # 1056

TIP_LOOKAHEAD_STEPS: int = 16
TIP_LOOKAHEAD_STRIDE: int = 2
TIP_LOOKAHEAD_FRAMES: int = TIP_LOOKAHEAD_STEPS // TIP_LOOKAHEAD_STRIDE  # 8
TIP_LOOKAHEAD_DIM: int = TIP_LOOKAHEAD_FRAMES * NUM_FINGERTIPS * 4  # 320

GOAL_DIM: int = KEY_LOOKAHEAD_DIM + TIP_LOOKAHEAD_DIM  # 1376
PROPRIO_DIM: int = STATE_DIM + ACTION_DIM  # 378
OBS_DIM: int = PROPRIO_DIM + GOAL_DIM  # 1754

# Slices into MuJoCo qpos / qvel [146]
QPOS_KEYS = slice(0, 88)
QPOS_LEFT_ARM = slice(88, 95)
QPOS_LEFT_HAND = slice(95, 117)
QPOS_RIGHT_ARM = slice(117, 124)
QPOS_RIGHT_HAND = slice(124, 146)
QPOS_ROBOT = slice(88, 146)

# Slices into action [56]
ACT_LEFT_FINGERS = slice(0, 22)
ACT_RIGHT_FINGERS = slice(22, 44)
ACT_FINGERS = slice(0, 44)
ACT_WRISTS = slice(44, 56)

# Slices into flat state [322]
STATE_Q_ROBOT = slice(0, 58)
STATE_DQ_ROBOT = slice(58, 116)
STATE_X_TIP = slice(116, 146)
STATE_P_KEY = slice(146, 234)
STATE_V_KEY = slice(234, 322)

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


@dataclasses.dataclass
class XMimicPianoConfig:
    """Hyperparameters for the XMimic JAX/XLA Virtuoso-Sharpa piano trainer."""

    # Simulation & collection
    num_envs: int = 2048
    buffer_steps: int = 1000
    max_episode_steps: int = 500
    rollout_steps: int = 8  # control steps collected per iteration (8 * 2048 = 16,384 env-steps/iter)
    warmup_collect_steps: int = 64
    warmup_wm_updates: int = 240
    nconmax: int = 64
    njmax: int = 320
    phys_graph: str = "staged"  # staged | staged_ex | warp

    # Imagination & RL
    H: int = 32  # BPTT horizon
    K: int = 10  # WM rollout window
    gamma: float = 0.98
    lam: float = 0.95
    wm_batch: int = 1536
    wm_updates: int = 4
    policy_batch: int = 2048
    critic_epochs: int = 2
    critic_minibatches: int = 4
    critic_huber_delta: float = 1.0

    # Networks (XMimic style: RMSNorm/LayerNorm + SiLU/GELU, bf16 matmuls)
    policy_arch: str = "encdec"  # encdec (XMimic hoisted goal encoder) | flat (Virtuoso MLP)
    enc_hidden: str = "1024,512,256"
    z_dim: int = 128
    dec_hidden: str = "1024,1024,512"
    flat_pi_hidden: str = "1536,1536,1536"
    critic_hidden: str = "1024,512,256"
    robot_hidden: str = "1664,1664,1664,1664"
    key_hidden: str = "256,256,256"
    wm_norm: str = "rms"  # rms | ln
    pi_norm: str = "ln"  # ln | rms | none
    critic_norm: str = "ln"  # ln | rms | none
    wm_act: str = "silu"  # silu | gelu
    pi_act: str = "gelu"  # gelu | elu | silu
    critic_act: str = "gelu"
    pi_out_gain: float = 0.01

    # Optimization (XMimic MuonAdam + Policy EMA + robust cotangent clipping)
    optimizer: str = "muon"  # muon | adam
    wm_lr: float = 3e-4
    wm_weight_decay: float = 1e-4
    policy_lr: float = 3e-4
    policy_lr_min: float = 5e-5
    policy_beta2: float = 0.95
    critic_lr: float = 3e-4
    wm_grad_clip: float = 1.0
    policy_grad_clip: float = 1.0
    policy_elem_grad_clip: float = 0.1
    critic_grad_clip: float = 1.0
    pi_gclip: float = 4.0  # XMimic per-step cotangent median-ratio clip (0 disables)
    pi_ema: float = 0.95  # XMimic policy weight average (0 disables)
    lr_cosine_iters: int = 1200

    # Action smoothing, exploration, IK bounds
    action_ema: float = 0.5
    noise_finger: float = 0.05
    noise_palm: float = 0.01
    wrist_pos_x: float = 0.14
    wrist_pos_y: float = 0.42
    wrist_pos_z: float = 0.14
    wrist_rot: float = 0.45

    # Virtuoso rewards (incorporating wm-rl lessons #21-#29!)
    missed_key_weight: float = -1.0
    wrong_key_weight: float = -1.0
    key_bounce_weight: float = -0.5
    restrike_weight: float = -1.0
    # Normalized-Huber scale: -30.0 * huber(d, 0.01) = -0.30 * (huber/delta)
    fingertip_tracking_weight: float = -30.0
    fingertip_tracking_end: float = -10.0  # anneal down slightly once hands align, or equal to disable
    fingertip_anneal_iters: int = 500
    xy_tip_weight: float = 0.0  # optional horizontal-only XY tracking bonus
    action_rate_weight: float = -0.05
    action_jitter_weight: float = -0.3

    # Active-key WM loss boost & endpoint start sampling (wm-rl lessons)
    active_key_boost: float = 2.0
    endpoint_start_frac: float = 0.20  # 10% early (t<=24) + 10% late (last 40 steps) for Key 27 coverage

    # WM loss weights & sigmas (exact Virtuoso)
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

    # Run schedule & outputs
    song: str = "twinkle_twinkle"  # twinkle_twinkle | rondo_alla_turca
    iterations: int = 800
    chunk_size: int = 25  # iterations compiled into ONE XLA program (also eval/log cadence!)
    max_minutes: float = 0.0
    target_f1: float = 0.90
    key_press_threshold: float = 0.5
    seed: int = 42
    xml_path: str = "assets/virtuoso_146dof.xml"
    metadata_path: str = "assets/scene_metadata.json"
    out_dir: str = "xmimic_port/outputs/run1"
    resume_ckpt: str = ""
    imag_remat: str = "none"  # none | dots | full
    eval_both: int = 1  # 1 = evaluate both EMA and live; 0 = EMA only (2x faster eval on long songs)

    @property
    def wrist_pos_scale(self) -> tuple[float, float, float]:
        return (self.wrist_pos_x, self.wrist_pos_y, self.wrist_pos_z)

    @property
    def wrist_rot_scale(self) -> tuple[float, float, float]:
        return (self.wrist_rot, self.wrist_rot, self.wrist_rot)


def parse_widths(s: str) -> tuple[int, ...]:
    return tuple(int(x.strip()) for x in s.split(",") if x.strip())


def parse_args(argv: list[str] | None = None) -> XMimicPianoConfig:
    parser = argparse.ArgumentParser(description="Train XMimic JAX/XLA Virtuoso 146-DoF Piano")
    for field in dataclasses.fields(XMimicPianoConfig):
        parser.add_argument(
            f"--{field.name}",
            type=type(field.default),
            default=field.default,
        )
    args = parser.parse_args(argv)
    return XMimicPianoConfig(**vars(args))
