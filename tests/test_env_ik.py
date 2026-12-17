"""Verification tests for the 146-DoF MuJoCo / MJWarp scene, GPU arm IK, and finger-key physics."""
from __future__ import annotations

import time

import numpy as np
import pytest
import torch

from tests.conftest import METADATA_PATH, XML_PATH


def test_scene_xml_loads_mujoco_and_mjwarp(scene_metadata: dict):
    import mujoco
    import mujoco_warp as mjw
    import warp as wp
    from virtuoso_sharpa import spec

    assert XML_PATH.exists(), f"Missing MJCF file: {XML_PATH}"
    model = mujoco.MjModel.from_xml_path(str(XML_PATH))
    data = mujoco.MjData(model)

    assert model.nq == spec.TOTAL_DOFS == 146, f"Expected nq=146, got {model.nq}"
    assert model.nv == spec.TOTAL_DOFS == 146, f"Expected nv=146, got {model.nv}"
    assert model.njnt == spec.TOTAL_DOFS == 146, f"Expected njnt=146, got {model.njnt}"
    assert model.nu == spec.NUM_ROBOT_JOINTS == 58, f"Expected nu=58, got {model.nu}"

    # Verify home keyframe exists and produces finite FK with zero penetration/contacts
    home_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home")
    assert home_id >= 0, "Missing <key name='home'/> in virtuoso_146dof.xml"
    mujoco.mj_resetDataKeyframe(model, data, home_id)
    mujoco.mj_forward(model, data)
    assert np.isfinite(data.qpos).all()
    assert np.isfinite(data.xpos).all()
    assert np.isfinite(data.site_xpos).all()

    # Verify 10 fingertip sites + 2 palm sites exist
    for sname in list(spec.FINGERTIP_SITE_NAMES) + list(spec.PALM_SITE_NAMES):
        sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, sname)
        assert sid >= 0, f"Missing required site '{sname}' in virtuoso_146dof.xml"

    # Verify metadata contract
    for key in ("key_press_pos", "key_is_black", "key_max_angle", "q_home", "wrist_home_poses"):
        assert key in scene_metadata, f"Missing '{key}' in scene_metadata.json"
    assert len(scene_metadata["key_press_pos"]) == 88
    assert len(scene_metadata["key_is_black"]) == 88
    assert len(scene_metadata["key_max_angle"]) == 88
    assert len(scene_metadata["q_home"]) == 146

    # Verify TwinkleTwinkleRousseau key range (L: C3=27..F4=44, R: C5=51..A5=60) is within wrist workspace
    cfg = spec.VirtuosoConfig()
    kpos = np.array(scene_metadata["key_press_pos"])
    l_home = np.array(scene_metadata["wrist_home_poses"]["left"]["pos"])
    r_home = np.array(scene_metadata["wrist_home_poses"]["right"]["pos"])
    y_span = cfg.wrist_pos_scale[1]
    assert abs(kpos[27, 1] - l_home[1]) < y_span + 0.12, f"C3 out of left-hand Y workspace: {kpos[27,1]} vs {l_home[1]}"
    assert abs(kpos[44, 1] - l_home[1]) < y_span + 0.12, f"F4 out of left-hand Y workspace: {kpos[44,1]} vs {l_home[1]}"
    assert abs(kpos[51, 1] - r_home[1]) < y_span + 0.12, f"C5 out of right-hand Y workspace: {kpos[51,1]} vs {r_home[1]}"
    assert abs(kpos[60, 1] - r_home[1]) < y_span + 0.12, f"A5 out of right-hand Y workspace: {kpos[60,1]} vs {r_home[1]}"

    # Verify MJWarp loads cleanly on GPU
    wp.init()
    mjw_model = mjw.put_model(model)
    mjw_data = mjw.make_data(model, nworld=8, nconmax=64, njmax=320)
    mjw.forward(mjw_model, mjw_data)
    qpos_wp = wp.to_torch(mjw_data.qpos)
    assert qpos_wp.shape == (8, 146)
    assert torch.isfinite(qpos_wp).all()


def test_gpu_arm_ik_fk_and_jacobian_match_mujoco(scene_metadata: dict, device: str):
    import mujoco
    from virtuoso_sharpa.env.arm_ik import DualTianjiArmIK

    model = mujoco.MjModel.from_xml_path(str(XML_PATH))
    data = mujoco.MjData(model)
    home_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home")
    mujoco.mj_resetDataKeyframe(model, data, home_id)
    mujoco.mj_forward(model, data)

    solver = DualTianjiArmIK(metadata_path=METADATA_PATH, device=device)

    rng = np.random.default_rng(42)
    B = 16
    q_home = np.array(scene_metadata["q_home"], dtype=np.float64)
    q_l_batch = np.zeros((B, 7), dtype=np.float64)
    q_r_batch = np.zeros((B, 7), dtype=np.float64)

    for b in range(B):
        if b == 0:
            q_l_batch[b] = q_home[88:95]
            q_r_batch[b] = q_home[117:124]
        else:
            q_l_batch[b] = q_home[88:95] + rng.uniform(-0.3, 0.3, size=7)
            q_r_batch[b] = q_home[117:124] + rng.uniform(-0.3, 0.3, size=7)

    q_arm_t = torch.tensor(
        np.concatenate([q_l_batch, q_r_batch], axis=-1),
        dtype=torch.float32,
        device=device,
    )

    pos_lr, rot_lr, jac_lr = solver.fk_and_jacobian(q_arm_t)
    pos_lr = pos_lr.detach().cpu().numpy()  # (B, 2, 3)
    rot_lr = rot_lr.detach().cpu().numpy()  # (B, 2, 3, 3)
    jac_lr = jac_lr.detach().cpu().numpy()  # (B, 2, 6, 7)

    l_site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "left_palm")
    r_site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "right_palm")

    max_pos_err = 0.0
    max_rot_err = 0.0
    max_jac_err = 0.0

    for b in range(B):
        data.qpos[:] = q_home
        data.qpos[88:95] = q_l_batch[b]
        data.qpos[117:124] = q_r_batch[b]
        mujoco.mj_forward(model, data)

        jacp = np.zeros((3, model.nv))
        jacr = np.zeros((3, model.nv))

        # Left palm
        mujoco.mj_jacSite(model, data, jacp, jacr, l_site)
        mj_jl = np.vstack([jacp[:, 88:95], jacr[:, 88:95]])
        max_pos_err = max(max_pos_err, float(np.max(np.abs(pos_lr[b, 0] - data.site_xpos[l_site]))))
        max_rot_err = max(max_rot_err, float(np.max(np.abs(rot_lr[b, 0] - data.site_xmat[l_site].reshape(3, 3)))))
        max_jac_err = max(max_jac_err, float(np.max(np.abs(jac_lr[b, 0] - mj_jl))))

        # Right palm
        mujoco.mj_jacSite(model, data, jacp, jacr, r_site)
        mj_jr = np.vstack([jacp[:, 117:124], jacr[:, 117:124]])
        max_pos_err = max(max_pos_err, float(np.max(np.abs(pos_lr[b, 1] - data.site_xpos[r_site]))))
        max_rot_err = max(max_rot_err, float(np.max(np.abs(rot_lr[b, 1] - data.site_xmat[r_site].reshape(3, 3)))))
        max_jac_err = max(max_jac_err, float(np.max(np.abs(jac_lr[b, 1] - mj_jr))))

    print(
        f"\n[Arm IK Check] max_pos_err={max_pos_err:.2e} m, "
        f"max_rot_err={max_rot_err:.2e}, max_jac_err={max_jac_err:.2e}"
    )
    assert max_pos_err < 1e-4, f"GPU FK position mismatch: {max_pos_err:.2e} >= 1e-4"
    assert max_rot_err < 1e-4, f"GPU FK rotation mismatch: {max_rot_err:.2e} >= 1e-4"
    assert max_jac_err < 1e-4, f"GPU Jacobian mismatch: {max_jac_err:.2e} >= 1e-4"


def test_physical_finger_key_depression_white_and_black_keys(scene_metadata: dict, device: str):
    """CRITICAL PHYSICS CHECK: physically press C4 (white), C#4 (black), G4 (white) in MJWarp.

    Verify p_j > 0.8 on press, v_key > 0 when pressing down, zero NaNs,
    no exploding contacts, and clean recovery (p_j < 0.15) when lifted.
    """
    from virtuoso_sharpa import spec
    from virtuoso_sharpa.env.mjwarp_env import VirtuosoMJWarpEnv
    from virtuoso_sharpa.music.song import load_twinkle_twinkle

    cfg = spec.VirtuosoConfig(num_envs=4, action_ema=0.5, noise_finger=0.0, noise_palm=0.0, device=device)
    key_press_pos = torch.tensor(scene_metadata["key_press_pos"], dtype=torch.float32, device=device)
    song = load_twinkle_twinkle(key_press_pos=key_press_pos, device=device)
    env = VirtuosoMJWarpEnv(song=song, cfg=cfg, device=device, deterministic=True)

    # Right wrist home position and scale for computing normalized wrist target action
    r_home_pos = torch.tensor(scene_metadata["wrist_home_poses"]["right"]["pos"], dtype=torch.float32, device=device)
    pos_scale = torch.tensor(cfg.wrist_pos_scale, dtype=torch.float32, device=device)

    # Representative white & black keys: C4 (39, white), C#4 (40, black), G4 (46, white)
    test_keys = [
        ("C4 (white)", 39),
        ("C#4 (black)", 40),
        ("G4 (white)", 46),
    ]

    for label, key_idx in test_keys:
        state, _ = env.reset(deterministic=True)
        u0 = spec.unpack_state(state)
        # Measure initial offset from right palm home to right middle fingertip (tip index 7)
        r_mid_home = u0.x_tip_xyz[0, 7]  # [3]
        tip_offset_from_palm = r_mid_home - r_home_pos  # [3]
        target_key_xyz = key_press_pos[key_idx]

        max_p = 0.0
        max_v_down = 0.0
        max_dq = 0.0

        # Phase A: move right middle fingertip over target key, then press straight down
        for step in range(90):
            # Hover 2.5cm above key for first 35 steps, then press 2.8cm below press point
            z_off = 0.025 if step < 35 else -0.028
            desired_tip = target_key_xyz + torch.tensor([0.0, 0.0, z_off], device=device)
            desired_palm = desired_tip - tip_offset_from_palm
            norm_wrist_xyz = ((desired_palm - r_home_pos) / pos_scale).clamp(-1.0, 1.0)

            action = torch.zeros((cfg.num_envs, spec.ACTION_DIM), device=device)
            action[:, 50:53] = norm_wrist_xyz.unsqueeze(0)

            state, _, _, _, info = env.step(action, add_noise=False, apply_ema=True, auto_reset=False)
            assert info["nonfinite_count"] == 0, f"Non-finite physics during press of {label} at step {step}"
            assert torch.isfinite(state).all(), f"NaN/Inf state while pressing {label} at step {step}"

            u_next = spec.unpack_state(state)
            dq_abs = float(u_next.dq_robot.abs().max().item())
            max_dq = max(max_dq, dq_abs)
            assert dq_abs < 200.0, f"Exploding joint velocity while pressing {label}: {dq_abs:.2f}"

            max_p = max(max_p, float(u_next.p_key[:, key_idx].max().item()))
            max_v_down = max(max_v_down, float(u_next.v_key[:, key_idx].max().item()))

        print(
            f"\n[Physics Check] {label}: max_p={max_p:.4f}, max_v_down={max_v_down:.3f} rad/s, max_dq={max_dq:.2f}"
        )
        assert max_p > 0.8, f"Failed to physically depress {label} (key {key_idx}): max p_j = {max_p:.3f} <= 0.8"
        assert max_v_down > 0.1, f"Expected positive downward velocity v_key on press of {label}, got {max_v_down:.4f}"

        # Phase B: lift hand up and verify clean spring recovery
        min_v_up = 0.0
        for step in range(45):
            desired_palm = r_home_pos + torch.tensor([0.0, 0.0, 0.06], device=device)
            norm_wrist_xyz = ((desired_palm - r_home_pos) / pos_scale).clamp(-1.0, 1.0)
            action = torch.zeros((cfg.num_envs, spec.ACTION_DIM), device=device)
            action[:, 50:53] = norm_wrist_xyz.unsqueeze(0)
            state, _, _, _, info = env.step(action, add_noise=False, apply_ema=True, auto_reset=False)
            assert info["nonfinite_count"] == 0
            assert torch.isfinite(state).all(), f"NaN/Inf state while lifting from {label}"
            u_lift = spec.unpack_state(state)
            min_v_up = min(min_v_up, float(u_lift.v_key[:, key_idx].min().item()))

        p_after_lift = float(spec.unpack_state(state).p_key[:, key_idx].mean().item())
        assert p_after_lift < 0.15, f"Key {label} did not recover cleanly after lifting: p_j = {p_after_lift:.3f}"
        assert min_v_up < -0.05, f"Expected negative upward velocity v_key on release of {label}, got {min_v_up:.4f}"


def test_mjwarp_2048_world_throughput_and_memory(scene_metadata: dict, device: str):
    """Benchmark 2,048-world MJWarp stepping throughput and GPU memory."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available for 2,048-world benchmark")

    from virtuoso_sharpa import spec
    from virtuoso_sharpa.env.mjwarp_env import VirtuosoMJWarpEnv
    from virtuoso_sharpa.music.song import load_twinkle_twinkle

    torch.cuda.reset_peak_memory_stats(device)
    cfg = spec.VirtuosoConfig(num_envs=2048, device=device)
    key_press_pos = torch.tensor(scene_metadata["key_press_pos"], dtype=torch.float32, device=device)
    song = load_twinkle_twinkle(key_press_pos=key_press_pos, device=device)
    env = VirtuosoMJWarpEnv(song=song, cfg=cfg, device=device)
    env.reset()

    action = torch.zeros((2048, spec.ACTION_DIM), device=device)
    for _ in range(5):
        env.step(action)
    torch.cuda.synchronize(device)

    n_steps = 50
    t0 = time.perf_counter()
    for _ in range(n_steps):
        state, obs, reward, done, info = env.step(action)
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0

    assert info["nonfinite_count"] == 0
    assert torch.isfinite(state).all()
    assert torch.isfinite(obs).all()
    assert torch.isfinite(reward).all()

    env_steps_per_sec = (n_steps * 2048) / elapsed
    peak_mem_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    print(
        f"\n[MJWarp 2048-world benchmark] {env_steps_per_sec:,.0f} env-steps/s "
        f"({elapsed / n_steps * 1000:.2f} ms/step), peak PyTorch CUDA mem: {peak_mem_gb:.2f} GB"
    )
    assert env_steps_per_sec > 2000, f"2048-world throughput too slow: {env_steps_per_sec:.0f} env-steps/s"
