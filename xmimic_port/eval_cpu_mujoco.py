"""Independent bit-deterministic CPU MuJoCo C & 3x MJWarp GPU audit for XMimic piano policies.

Evaluates a saved `.npz` policy (`best_policy.npz`) on `TwinkleTwinkleRousseau` using:
  1. Exact CPU MuJoCo C (`mujoco.mj_step`, 5 substeps @ dt=0.004s = 50 Hz) + `DualTianjiArmIK`
  2. 3x independent `ThinPianoPhysics` (MuJoCo Warp GPU) rollouts
and computes exact apples-to-apples `compute_note_f1(threshold=0.5)` + LH/RH recall breakdown.
"""

from __future__ import annotations

import argparse
import json
import pathlib
from typing import Any

import jax
import jax.numpy as jnp
import mujoco
import numpy as np

from . import nets
from .arm_ik import DualTianjiArmIK
from .config import (
    ACTION_DIM,
    ACT_FINGERS,
    ACT_LEFT_FINGERS,
    ACT_RIGHT_FINGERS,
    ACT_WRISTS,
    FINGERTIP_SITE_NAMES,
    NUM_KEYS,
    PHYSICS_SUBSTEPS,
    QPOS_KEYS,
    QPOS_LEFT_ARM,
    QPOS_RIGHT_ARM,
    QPOS_ROBOT,
    XMimicPianoConfig,
    parse_widths,
)
from .song import compute_note_f1, load_song_jax
from .thin_physics import ThinPianoPhysics
from .train import load_policy_npz


def evaluate_cpu_mujoco(ckpt_path: pathlib.Path) -> dict[str, Any]:
    raw = np.load(ckpt_path, allow_pickle=False)
    meta = json.loads(str(raw["meta"]))
    cfg_dict = meta["config"]
    cfg = XMimicPianoConfig(**{k: v for k, v in cfg_dict.items() if hasattr(XMimicPianoConfig, k)})

    # Rebuild policy template and load weights
    pi_t, pi_b_t = nets.pi_init(
        jax.random.PRNGKey(0),
        arch=cfg.policy_arch,
        enc_hidden=parse_widths(cfg.enc_hidden),
        z_dim=cfg.z_dim,
        dec_hidden=parse_widths(cfg.dec_hidden),
        flat_hidden=parse_widths(cfg.flat_pi_hidden),
        norm=cfg.pi_norm,
        out_gain=cfg.pi_out_gain,
    )
    pi_params, pi_bufs = load_policy_npz(ckpt_path, (pi_t, pi_b_t))

    # Load exact MuJoCo C model & metadata
    mj_model = mujoco.MjModel.from_xml_path(cfg.xml_path)
    mj_data = mujoco.MjData(mj_model)
    scene_meta = json.loads(pathlib.Path(cfg.metadata_path).read_text(encoding="utf-8"))
    tip_ids = np.asarray(
        [mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SITE, s) for s in FINGERTIP_SITE_NAMES],
        dtype=np.int32,
    )
    q_home = np.asarray(scene_meta["q_home"], dtype=np.float64)
    ctrl_home = np.asarray(scene_meta["ctrl_home"], dtype=np.float64)
    key_max_angle = np.maximum(np.asarray(scene_meta["key_max_angle"], dtype=np.float32), 1e-4)
    finger_lim = np.asarray(scene_meta["finger_limits"], dtype=np.float32)
    q_finger_home = np.asarray(scene_meta["q_finger_home"], dtype=np.float32)
    finger_pos_span = np.maximum(finger_lim[:, 1] - q_finger_home, 1e-4)
    finger_neg_span = np.maximum(q_finger_home - finger_lim[:, 0], 1e-4)

    ik = DualTianjiArmIK(cfg.metadata_path)
    song_jax, song_summary = load_song_jax(cfg.song, cfg.metadata_path)
    goal_table_np = np.asarray(song_jax["goal_table"], dtype=np.float32)
    T = int(song_summary["num_steps"])

    @jax.jit
    def policy_and_ctrl(qpos, qvel, x_tip, prev_a, goal):
        q_robot = qpos[QPOS_ROBOT]
        dq_robot = qvel[QPOS_ROBOT]
        p_key = jnp.clip(qpos[QPOS_KEYS] / jnp.asarray(key_max_angle), 0.0, 1.0)
        v_key = qvel[QPOS_KEYS]
        state = jnp.concatenate([q_robot, dq_robot, x_tip, p_key, v_key], axis=-1)[None]
        raw_a = nets.pi_apply(
            pi_params,
            pi_bufs,
            state,
            prev_a[None],
            goal[None],
            arch=cfg.policy_arch,
            act_name=cfg.pi_act,
            mm_out_bf16=False,
        )[0]
        applied_a = jnp.clip(cfg.action_ema * jnp.clip(raw_a, -1.0, 1.0) + (1.0 - cfg.action_ema) * prev_a, -1.0, 1.0)
        a_f = applied_a[ACT_FINGERS]
        q_f_tgt = q_finger_home + jnp.maximum(a_f, 0.0) * finger_pos_span + jnp.minimum(a_f, 0.0) * finger_neg_span
        q_arm_cur = jnp.concatenate([qpos[QPOS_LEFT_ARM], qpos[QPOS_RIGHT_ARM]], axis=-1)[None]
        q_arm_tgt = ik.solve_delta_ik(
            q_arm_cur,
            applied_a[ACT_WRISTS][None],
            pos_scale=cfg.wrist_pos_scale,
            rot_scale=cfg.wrist_rot_scale,
            n_iters=2,
        )[0]
        ctrl = jnp.concatenate(
            [q_arm_tgt[0:7], q_f_tgt[ACT_LEFT_FINGERS], q_arm_tgt[7:14], q_f_tgt[ACT_RIGHT_FINGERS]],
            axis=-1,
        )
        return applied_a, ctrl

    # Deterministic CPU MuJoCo C rollout from t=0
    mj_data.qpos[:] = q_home
    mj_data.qvel[:] = 0.0
    mj_data.ctrl[:] = ctrl_home
    mujoco.mj_forward(mj_model, mj_data)

    prev_a = jnp.zeros((ACTION_DIM,), dtype=jnp.float32)
    p_key_traj = np.zeros((T, NUM_KEYS), dtype=np.float32)
    for t in range(T):
        x_tip = mj_data.site_xpos[tip_ids].reshape(30).astype(np.float32)
        applied_a, ctrl = policy_and_ctrl(
            jnp.asarray(mj_data.qpos, jnp.float32),
            jnp.asarray(mj_data.qvel, jnp.float32),
            jnp.asarray(x_tip, jnp.float32),
            prev_a,
            jnp.asarray(goal_table_np[t], jnp.float32),
        )
        prev_a = applied_a
        mj_data.ctrl[:] = np.asarray(ctrl, dtype=np.float64)
        for _ in range(PHYSICS_SUBSTEPS):
            mujoco.mj_step(mj_model, mj_data)
        p_key_traj[t] = np.clip(mj_data.qpos[QPOS_KEYS].astype(np.float32) / key_max_angle, 0.0, 1.0)

    cpu_f1 = compute_note_f1(p_key_traj, song_summary["due_keys_np"], threshold=cfg.key_press_threshold)
    lh_key_set = set(song_summary.get("lh_keys", []))
    rh_key_set = set(song_summary.get("rh_keys", []))
    lh_keys = [k for k in cpu_f1["per_key_recall"] if k in lh_key_set] if lh_key_set else [k for k in cpu_f1["per_key_recall"] if k <= 44]
    rh_keys = [k for k in cpu_f1["per_key_recall"] if k in rh_key_set] if rh_key_set else [k for k in cpu_f1["per_key_recall"] if k > 44]
    lh_rec = float(np.mean([cpu_f1["per_key_recall"][k] for k in lh_keys])) if lh_keys else 0.0
    rh_rec = float(np.mean([cpu_f1["per_key_recall"][k] for k in rh_keys])) if rh_keys else 0.0

    # Also run 3x independent MJWarp GPU evals (if GPU visible)
    mjw_f1s = []
    if any(d.platform == "gpu" for d in jax.devices()):
        phys = ThinPianoPhysics(
            xml_path=cfg.xml_path,
            metadata_path=cfg.metadata_path,
            num_envs=1,
            graph_mode=cfg.phys_graph,
        )
        goal_j = song_jax["goal_table"]

        @jax.jit
        def eval_mjw():
            qpos0 = jnp.asarray(phys.q_home_np)[None]
            qvel0 = jnp.zeros((1, 146), jnp.float32)
            warm0 = jnp.zeros((1, 146), jnp.float32)
            xt0 = jnp.asarray(phys.x_tip_home_np)[None]
            pa0 = jnp.zeros((1, ACTION_DIM), jnp.float32)

            def body(st, t_idx):
                qp, qv, wm, xt, pa = st
                s = phys.extract_state(qp, qv, xt)
                raw_a = nets.pi_apply(
                    pi_params, pi_bufs, s, pa, goal_j[t_idx][None],
                    arch=cfg.policy_arch, act_name=cfg.pi_act, mm_out_bf16=False,
                )
                ap = jnp.clip(cfg.action_ema * jnp.clip(raw_a, -1.0, 1.0) + (1.0 - cfg.action_ema) * pa, -1.0, 1.0)
                qp1, qv1, wm1, xt1 = phys.step(qp, qv, wm, ap, cfg.wrist_pos_scale, cfg.wrist_rot_scale)
                p1 = jnp.clip(qp1[0, QPOS_KEYS] / jnp.asarray(phys.key_max_angle_np), 0.0, 1.0)
                return (qp1, qv1, wm1, xt1, ap), p1

            _, traj = jax.lax.scan(body, (qpos0, qvel0, warm0, xt0, pa0), jnp.arange(T, dtype=jnp.int32))
            return traj

        for _ in range(3):
            p_mjw = np.asarray(jax.device_get(eval_mjw()), dtype=np.float32)
            r_mjw = compute_note_f1(p_mjw, song_summary["due_keys_np"], threshold=cfg.key_press_threshold)
            mjw_f1s.append(round(r_mjw["f1"], 4))

    result = {
        "ckpt": str(ckpt_path),
        "saved_iter": meta.get("iter"),
        "cpu_mujoco": {
            "f1": round(cpu_f1["f1"], 4),
            "precision": round(cpu_f1["precision"], 4),
            "recall": round(cpu_f1["recall"], 4),
            "onset_f1": round(cpu_f1["onset_f1"], 4),
            "onset_precision": round(cpu_f1["onset_precision"], 4),
            "onset_recall": round(cpu_f1["onset_recall"], 4),
            "lh_mean_key_recall": round(lh_rec, 4),
            "rh_mean_key_recall": round(rh_rec, 4),
            "max_p_key": round(float(p_key_traj.max()), 4),
            "tp": cpu_f1["tp"],
            "fp": cpu_f1["fp"],
            "fn": cpu_f1["fn"],
            "per_key_recall": cpu_f1["per_key_recall"],
        },
        "mjwarp_3x_f1": mjw_f1s,
        "mjwarp_3x_mean": round(float(np.mean(mjw_f1s)), 4) if mjw_f1s else None,
    }
    return result


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=str, default="xmimic_port/outputs/run1_muon_encdec/best_policy.npz")
    p.add_argument("--save_json", type=str, default="xmimic_port/outputs/run1_muon_encdec/audit_cpu_mujoco.json")
    args = p.parse_args()
    res = evaluate_cpu_mujoco(pathlib.Path(args.ckpt))
    if args.save_json:
        pathlib.Path(args.save_json).write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
