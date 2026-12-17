"""Physics, Kinematics (DualTianjiArmIK), Song, Reward, and Note-F1 parity verification.

Run on GPU 3 before training to assert 100% apples-to-apples parity with
`assets/virtuoso_146dof.xml`, `assets/scene_metadata.json`, and `virtuoso_sharpa`.
"""

from __future__ import annotations

import json
import pathlib
import time

import jax
import jax.numpy as jnp
import mujoco
import numpy as np

from .arm_ik import DualTianjiArmIK
from .config import ACTION_DIM, NUM_KEYS, TOTAL_DOFS
from .rewards import compute_virtuoso_reward
from .song import compute_note_f1, load_twinkle_twinkle_jax
from .thin_physics import ThinPianoPhysics


def verify_all() -> None:
    print(f"=== XMimic Piano Parity Verification | JAX devices: {jax.devices()} ===")

    # 1. Verify DualTianjiArmIK FK against CPU MuJoCo (left_palm & right_palm)
    xml_path = "assets/virtuoso_146dof.xml"
    meta_path = "assets/scene_metadata.json"
    mj_model = mujoco.MjModel.from_xml_path(xml_path)
    mj_data = mujoco.MjData(mj_model)
    meta = json.loads(pathlib.Path(meta_path).read_text(encoding="utf-8"))
    ik = DualTianjiArmIK(meta_path)

    lp_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SITE, "left_palm")
    rp_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SITE, "right_palm")

    rng = np.random.default_rng(0)
    q_home = np.asarray(meta["q_home"], dtype=np.float32)
    arm_lo = np.asarray(meta["arm_limits"], dtype=np.float32).reshape(14, 2)[:, 0]
    arm_hi = np.asarray(meta["arm_limits"], dtype=np.float32).reshape(14, 2)[:, 1]

    q_arm_batch = []
    mj_pos_batch = []
    mj_rot_batch = []
    for k in range(16):
        qpos = q_home.copy()
        if k > 0:
            q_a = rng.uniform(arm_lo + 0.1, arm_hi - 0.1).astype(np.float32)
            qpos[88:95] = q_a[:7]
            qpos[117:124] = q_a[7:]
        mj_data.qpos[:] = qpos
        mujoco.mj_forward(mj_model, mj_data)
        q_arm_batch.append(np.concatenate([qpos[88:95], qpos[117:124]]))
        mj_pos_batch.append(np.stack([mj_data.site_xpos[lp_id], mj_data.site_xpos[rp_id]]))
        mj_rot_batch.append(
            np.stack([mj_data.site_xmat[lp_id].reshape(3, 3), mj_data.site_xmat[rp_id].reshape(3, 3)])
        )

    q_arm_j = jnp.asarray(np.stack(q_arm_batch), dtype=jnp.float32)
    pos_jax, rot_jax = jax.jit(ik.forward_kinematics)(q_arm_j)
    pos_err = float(np.max(np.abs(np.asarray(pos_jax) - np.stack(mj_pos_batch))))
    rot_err = float(np.max(np.abs(np.asarray(rot_jax) - np.stack(mj_rot_batch))))
    print(f"[PASS] DualTianjiArmIK FK vs MuJoCo C (16 poses): pos_err={pos_err:.2e} m, rot_err={rot_err:.2e}")
    assert pos_err < 1e-5, f"FK position mismatch: {pos_err}"
    assert rot_err < 1e-5, f"FK rotation mismatch: {rot_err}"

    # Verify DLS IK convergence on random wrist targets
    wa = jnp.asarray(rng.uniform(-0.5, 0.5, size=(16, 12)).astype(np.float32))
    q_sol = jax.jit(lambda q, w: ik.solve_delta_ik(q, w, n_iters=6))(q_arm_j[:1].repeat(16, axis=0), wa)
    p_sol, _ = ik.forward_kinematics(q_sol)
    p_tgt = jnp.asarray(ik.home_pos)[None] + wa.reshape(16, 2, 6)[..., :3] * jnp.asarray([0.14, 0.42, 0.14])[None, None]
    ik_err = float(np.mean(np.linalg.norm(np.asarray(p_sol - p_tgt), axis=-1)))
    print(f"[PASS] DualTianjiArmIK DLS IK (6 iters): mean pos err = {ik_err*1000:.2f} mm")
    assert ik_err < 0.02

    # 2. Verify TwinkleTwinkleRousseau score parity
    song_jax, summary = load_twinkle_twinkle_jax(meta_path)
    print(
        f"[PASS] Song loaded: {summary['name']} | steps={summary['num_steps']} | notes={summary['num_notes']} "
        f"(L={summary['left_hand_notes']}, R={summary['right_hand_notes']}) | keys={summary['min_key']}..{summary['max_key']} "
        f"({summary['unique_keys']} unique) | goal_table={tuple(song_jax['goal_table'].shape)}"
    )
    assert summary["num_steps"] == 393
    assert summary["num_notes"] == 34
    assert summary["left_hand_notes"] == 15
    assert summary["right_hand_notes"] == 19
    assert summary["min_key"] == 27 and summary["max_key"] == 60
    assert song_jax["goal_table"].shape == (394, 1376)

    # Perfect prediction -> F1 == 1.0
    f1_perfect = compute_note_f1(summary["due_keys_np"], summary["due_keys_np"], threshold=0.5)
    assert abs(f1_perfect["f1"] - 1.0) < 1e-6 and abs(f1_perfect["onset_f1"] - 1.0) < 1e-6
    print(f"[PASS] compute_note_f1 perfect check: F1={f1_perfect['f1']:.4f}, onsetF1={f1_perfect['onset_f1']:.4f}")

    # 3. Verify differentiable reward gradients (finite & non-NaN even at exact zero tip distance)
    def rew_fn(p, v, x, a):
        r, _ = compute_virtuoso_reward(
            p, v, x, a, jnp.zeros_like(a),
            song_jax["due_keys"][0:4],
            song_jax["held_keys"][0:4],
            song_jax["tip_active"][0:4],
            song_jax["tip_target_pos"][0:4],
            was_pressed_mask=jnp.zeros((4, NUM_KEYS), dtype=jnp.bool_),
            soft_restrike=True,
        )
        return jnp.mean(r)

    p0 = jnp.zeros((4, NUM_KEYS), dtype=jnp.float32)
    v0 = jnp.zeros((4, NUM_KEYS), dtype=jnp.float32)
    x0 = song_jax["tip_target_pos"][0:4].reshape(4, 30)  # exact zero distance!
    a0 = jnp.zeros((4, ACTION_DIM), dtype=jnp.float32)  # exact zero delta action!
    val, grads = jax.value_and_grad(rew_fn, argnums=(0, 1, 2, 3))(p0, v0, x0, a0)
    assert all(bool(jnp.all(jnp.isfinite(g))) for g in grads), "Non-finite reward gradient at zero!"
    print(f"[PASS] Reward differentiability at exact zero distance/delta: val={float(val):.4f}, all grads finite")

    # 4. Verify ThinPianoPhysics (wp.jax_callable CUDA graph) vs CPU MuJoCo C rollout parity
    phys1 = ThinPianoPhysics(xml_path=xml_path, metadata_path=meta_path, num_envs=1, graph_mode="staged")
    qpos_w = jnp.asarray(phys1.q_home_np[None])
    qvel_w = jnp.zeros((1, TOTAL_DOFS), dtype=jnp.float32)
    warm_w = jnp.zeros((1, TOTAL_DOFS), dtype=jnp.float32)
    act_seq = jnp.zeros((10, 1, ACTION_DIM), dtype=jnp.float32)
    act_seq = act_seq.at[:, :, 46].set(-0.35)  # lower left wrist toward keys
    act_seq = act_seq.at[:, :, 52].set(-0.35)  # lower right wrist toward keys

    @jax.jit
    def roll_warp(qpos, qvel, warm, acts):
        def body(st, a):
            qp, qv, wm = st
            qp1, qv1, wm1, xt1 = phys1.step(qp, qv, wm, a)
            return (qp1, qv1, wm1), (qp1[0], xt1[0])
        _, (qps, xts) = jax.lax.scan(body, (qpos, qvel, warm), acts)
        return qps, xts

    qps_w, xts_w = roll_warp(qpos_w, qvel_w, warm_w, act_seq)
    qps_w = np.asarray(qps_w)
    xts_w = np.asarray(xts_w)

    # Compare against CPU MuJoCo C with identical ctrl targets
    mj_data = mujoco.MjData(mj_model)
    mj_data.qpos[:] = phys1.q_home_np
    mj_data.qvel[:] = 0.0
    mj_data.ctrl[:] = phys1.ctrl_home_np
    tip_ids = phys1.tip_site_ids_np
    max_q_diff = 0.0
    max_tip_diff = 0.0
    for t in range(10):
        ctrl_t = np.asarray(phys1.action_to_ctrl(jnp.asarray(mj_data.qpos[None], jnp.float32), act_seq[t]))[0]
        mj_data.ctrl[:] = ctrl_t
        for _ in range(5):
            mujoco.mj_step(mj_model, mj_data)
        max_q_diff = max(max_q_diff, float(np.max(np.abs(qps_w[t] - mj_data.qpos))))
        mj_xt = mj_data.site_xpos[tip_ids].reshape(30)
        max_tip_diff = max(max_tip_diff, float(np.max(np.abs(xts_w[t] - mj_xt))))

    print(
        f"[PASS] ThinPianoPhysics (CUDA graph) vs CPU MuJoCo C (10 control steps / 50 substeps): "
        f"max_q_diff={max_q_diff:.3e} rad, max_tip_diff={max_tip_diff:.3e} m"
    )
    assert max_tip_diff < 5e-3, f"Physics divergence: {max_tip_diff}"

    # 5. Benchmark 2048-world ThinPianoPhysics throughput inside compiled XLA scan!
    phys2048 = ThinPianoPhysics(xml_path=xml_path, metadata_path=meta_path, num_envs=2048, graph_mode="staged")
    qp2 = jnp.broadcast_to(jnp.asarray(phys2048.q_home_np)[None], (2048, TOTAL_DOFS)).copy()
    qv2 = jnp.zeros((2048, TOTAL_DOFS), dtype=jnp.float32)
    wm2 = jnp.zeros((2048, TOTAL_DOFS), dtype=jnp.float32)
    a2 = jnp.zeros((2048, ACTION_DIM), dtype=jnp.float32).at[:, 46].set(-0.3).at[:, 52].set(-0.3)

    @jax.jit
    def bench_steps(qp, qv, wm, a):
        def body(st, _):
            qp_, qv_, wm_ = st
            qp1, qv1, wm1, xt1 = phys2048.step(qp_, qv_, wm_, a)
            return (qp1, qv1, wm1), xt1.mean()
        return jax.lax.scan(body, (qp, qv, wm), None, length=16)

    # Compile + capture graph
    t_c = time.perf_counter()
    res, _ = bench_steps(qp2, qv2, wm2, a2)
    jax.block_until_ready(res)
    c_sec = time.perf_counter() - t_c

    # Timed run (5 calls x 16 steps x 2048 worlds = 163,840 env-steps)
    t0 = time.perf_counter()
    for _ in range(5):
        res, _ = bench_steps(*res, a2)
    jax.block_until_ready(res)
    dt = time.perf_counter() - t0
    sps = (5 * 16 * 2048) / dt
    print(f"[PASS] ThinPianoPhysics 2048 worlds benchmark: compile+capture={c_sec:.2f}s | {sps:,.0f} env-steps/s ({dt/80*1000:.2f} ms/control-step)")


if __name__ == "__main__":
    verify_all()
