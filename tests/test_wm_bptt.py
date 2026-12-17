"""Verification tests for Split World Model, Replay Buffer, Policy/Critic, and BPTT gradient flow."""
from __future__ import annotations

import pytest
import torch


def _count_params(module: torch.nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def test_spec_pack_unpack_roundtrip(device: str):
    from virtuoso_sharpa import spec

    assert spec.NUM_KEYS == 88
    assert spec.NUM_ARM_JOINTS == 14
    assert spec.NUM_FINGER_JOINTS == 44
    assert spec.NUM_ROBOT_JOINTS == 58
    assert spec.TOTAL_DOFS == 146
    assert spec.NUM_FINGERTIPS == 10
    assert spec.ACTION_DIM == 56
    assert spec.STATE_DIM == 322
    assert spec.OBS_DIM == 1754

    B = 4
    q_robot = torch.randn(B, 58, device=device)
    dq_robot = torch.randn(B, 58, device=device)
    x_tip = torch.randn(B, 10, 3, device=device)
    p_key = torch.rand(B, 88, device=device)
    v_key = torch.randn(B, 88, device=device)

    flat = spec.pack_state(q_robot, dq_robot, x_tip, p_key, v_key)
    assert flat.shape == (B, 322)
    out = spec.unpack_state(flat)
    assert torch.allclose(out["q_robot"], q_robot)
    assert torch.allclose(out["dq_robot"], dq_robot)
    assert torch.allclose(out.x_tip_xyz, x_tip)
    assert torch.allclose(out["p_key"], p_key)
    assert torch.allclose(out["v_key"], v_key)


def test_network_param_counts_and_shapes(key_press_pos: torch.Tensor, key_is_black: torch.Tensor, device: str):
    from virtuoso_sharpa import spec
    from virtuoso_sharpa.rl.policy import VirtuosoCritic, VirtuosoPolicy
    from virtuoso_sharpa.rl.world_model import VirtuosoWorldModel

    wm = VirtuosoWorldModel(key_press_pos=key_press_pos, key_is_black=key_is_black).to(device)
    policy = VirtuosoPolicy().to(device)
    critic = VirtuosoCritic().to(device)

    robot_params = _count_params(wm.robot_net)
    key_params = _count_params(wm.key_net)
    policy_params = _count_params(policy)
    critic_params = _count_params(critic)

    print(
        f"\n[Param Counts] Robot: {robot_params:,} ({robot_params/1e6:.2f}M), "
        f"Key: {key_params:,} ({key_params/1e6:.3f}M), "
        f"Policy: {policy_params:,} ({policy_params/1e6:.2f}M), "
        f"Critic: {critic_params:,} ({critic_params/1e6:.2f}M)"
    )

    # Exact MLP widths specified in plan:
    # Robot: 202->1664x4->146 (~8.91M), Key: 27->256x3->2 (~0.141M),
    # Policy: 1754->1536x3->56 (~7.51M), Critic: 1754->1024x3->1 (~3.90M)
    assert 8.5e6 <= robot_params <= 10.5e6, f"Robot MLP params {robot_params} unexpected"
    assert 0.12e6 <= key_params <= 0.18e6, f"Key MLP params {key_params} unexpected"
    assert 6.0e6 <= policy_params <= 8.0e6, f"Policy MLP params {policy_params} unexpected"
    assert 2.2e6 <= critic_params <= 4.2e6, f"Critic MLP params {critic_params} unexpected"

    # Forward shapes
    B = 8
    state = torch.randn(B, spec.STATE_DIM, device=device)
    action = torch.tanh(torch.randn(B, spec.ACTION_DIM, device=device))
    obs = torch.randn(B, spec.OBS_DIM, device=device)

    next_state = wm.step(state, action)
    assert next_state.shape == (B, spec.STATE_DIM)
    assert torch.isfinite(next_state).all()

    act_out = policy(obs)
    assert act_out.shape == (B, spec.ACTION_DIM)
    assert act_out.min().item() >= -1.0 - 1e-5 and act_out.max().item() <= 1.0 + 1e-5

    val_out = critic(obs)
    assert val_out.shape == (B,)
    assert torch.isfinite(val_out).all()


def test_critical_bptt_gradient_flow_missed_key_to_policy(
    key_press_pos: torch.Tensor,
    key_is_black: torch.Tensor,
    device: str,
):
    """CRITICAL GRADIENT CHECK:
    Verify non-zero, finite BPTT gradient flows ONLY from Missed-Key reward on p_key
    -> KeyNetwork -> nearest fingertip relative pos/vel -> RobotNetwork -> Policy weights!
    """
    from virtuoso_sharpa import spec
    from virtuoso_sharpa.rl.policy import VirtuosoPolicy
    from virtuoso_sharpa.rl.rewards import compute_virtuoso_reward
    from virtuoso_sharpa.rl.world_model import VirtuosoWorldModel

    wm = VirtuosoWorldModel(key_press_pos=key_press_pos, key_is_black=key_is_black).to(device)
    policy = VirtuosoPolicy().to(device)

    # Freeze world model exactly as in BPTT policy update
    wm.eval()
    for p in wm.parameters():
        p.requires_grad_(False)

    B = 16
    state = torch.randn(B, spec.STATE_DIM, device=device) * 0.1
    unpacked = spec.unpack_state(state)
    # Place fingertips near the keys so nearest-tip signals are realistic
    x_tip = key_press_pos[:10].unsqueeze(0).expand(B, -1, -1).clone() + 0.01
    p_key = torch.zeros(B, 88, device=device)
    v_key = torch.zeros(B, 88, device=device)
    state = spec.pack_state(unpacked["q_robot"], unpacked["dq_robot"], x_tip, p_key, v_key)

    obs = torch.randn(B, spec.OBS_DIM, device=device) * 0.1

    # 3-step imagined rollout
    total_missed_key_reward = torch.zeros(B, device=device)
    curr_state = state
    for _ in range(3):
        action = policy(obs)
        curr_state = wm.step(curr_state, action)
        next_u = spec.unpack_state(curr_state)

        # Isolate ONLY Missed-key reward on p_key!
        # Zero out fingertip_active, held_keys, and pass detached action == prev_action
        # so NO gradient can leak through action penalties or fingertip tracking!
        targets = {
            "due_keys": torch.zeros(B, 88, device=device),
            "held_keys": torch.zeros(B, 88, device=device),
            "note_onset": torch.zeros(B, 88, dtype=torch.bool, device=device),
            "fingertip_active": torch.zeros(B, 10, device=device),
            "fingertip_target_pos": torch.zeros(B, 10, 3, device=device),
            "sustain": torch.zeros(B, device=device),
        }
        targets["due_keys"][:, :10] = 1.0  # due keys near our fingertips

        zero_a = torch.zeros_like(action).detach()
        rew, _ = compute_virtuoso_reward(
            p_key=next_u["p_key"],
            v_key=next_u["v_key"].detach(),
            x_tip=next_u.x_tip_xyz.detach(),
            action=zero_a,
            prev_action=zero_a,
            step_targets=targets,
        )
        total_missed_key_reward = total_missed_key_reward + rew

    policy.zero_grad()
    loss = -total_missed_key_reward.mean()
    loss.backward()

    grad_norms = []
    for name, p in policy.named_parameters():
        if p.requires_grad:
            assert p.grad is not None, f"Policy parameter '{name}' received None gradient!"
            assert torch.isfinite(p.grad).all(), f"Policy parameter '{name}' received NaN/Inf gradient!"
            grad_norms.append(p.grad.norm().item())

    total_grad_norm = sum(grad_norms)
    assert total_grad_norm > 0.0, (
        "BPTT gradient from Missed-Key(p_key) -> KeyNetwork -> nearest tips -> RobotNetwork -> Policy is ZERO!"
    )


def test_replay_buffer_no_done_or_wrap_crossings(device: str):
    from virtuoso_sharpa import spec
    from virtuoso_sharpa.rl.replay_buffer import GPUReplayBuffer

    buf = GPUReplayBuffer(buffer_steps=30, num_envs=8, device=device)

    # Push 45 steps (forcing circular wraparound) with done flags every 12 steps
    for t in range(45):
        state = torch.full((8, spec.STATE_DIM), float(t), device=device)
        action = torch.zeros((8, spec.ACTION_DIM), device=device)
        prev_action = torch.zeros((8, spec.ACTION_DIM), device=device)
        song_step = torch.full((8,), t, dtype=torch.int32, device=device)
        done = torch.full((8,), (t % 12 == 11), dtype=torch.bool, device=device)
        was_pressed = torch.zeros((8, 88), dtype=torch.bool, device=device)
        buf.add(state, action, prev_action, song_step, done, was_pressed)

    windows = buf.sample_windows(batch_size=64, horizon=5)
    states = windows.states  # [B, K+1, 322]
    assert states.shape == (64, 6, spec.STATE_DIM)
    assert windows.actions.shape == (64, 5, spec.ACTION_DIM)

    # Consecutive steps in every sampled window must be strictly consecutive (t, t+1, ...)
    # and must never cross a done step (t % 12 == 11) in interior steps [:, :-1]
    t_vals = states[:, :, 0]
    diffs = t_vals[:, 1:] - t_vals[:, :-1]
    assert torch.allclose(diffs, torch.ones_like(diffs)), (
        f"Sampled window crossed buffer wraparound or non-contiguous boundary! diffs={diffs[:4]}"
    )
    interior_t = t_vals[:, :-1].to(torch.long)
    assert not (interior_t % 12 == 11).any(), "Sampled window crossed an episode done boundary!"

    # Also test sample_starts with max_song_step clamp
    starts = buf.sample_starts(batch_size=32, max_song_step=20)
    assert starts.state.shape == (32, spec.STATE_DIM)
    assert (starts.song_step <= 20).all()


def test_wm_k10_loss_decreases_on_synthetic_windows(
    key_press_pos: torch.Tensor,
    key_is_black: torch.Tensor,
    device: str,
):
    from virtuoso_sharpa import spec
    from virtuoso_sharpa.rl.world_model import VirtuosoWorldModel

    wm = VirtuosoWorldModel(key_press_pos=key_press_pos, key_is_black=key_is_black).to(device)
    opt = torch.optim.AdamW(wm.parameters(), lr=5e-4)

    B, K = 32, 10
    s0 = torch.randn(B, spec.STATE_DIM, device=device) * 0.05
    actions = torch.randn(B, K, spec.ACTION_DIM, device=device) * 0.1
    states = [s0]
    for _ in range(K):
        states.append(states[-1] + 0.002 * torch.randn_like(s0))
    windows = {
        "states": torch.stack(states, dim=1),
        "actions": actions,
    }

    wm.update_normalizers(windows["states"][:, 0], windows["actions"][:, 0], windows["states"][:, 1])

    losses = []
    for _ in range(15):
        opt.zero_grad()
        loss, metrics = wm.compute_wm_loss(windows, K=K)
        assert torch.isfinite(loss), f"Non-finite WM loss: {loss}"
        loss.backward()
        torch.nn.utils.clip_grad_norm_(wm.parameters(), 1.0)
        opt.step()
        losses.append(loss.item())

    assert losses[-1] < losses[0], f"WM loss failed to decrease: {losses[0]:.4f} -> {losses[-1]:.4f}"


def test_td_lambda_returns_exact(device: str):
    from virtuoso_sharpa.rl.trainer import compute_td_lambda_returns

    H, B = 10, 4
    gamma, lam = 0.98, 0.95
    # Constant reward r = 1.0, constant value V = 1/(1-gamma) = 50.0 -> fixed point G_t == 50.0!
    r = torch.ones((H, B), device=device)
    v = torch.full((H + 1, B), 1.0 / (1.0 - gamma), device=device)
    g = compute_td_lambda_returns(r, v, gamma=gamma, lam=lam)
    assert g.shape == (H, B)
    assert torch.allclose(g, v[:H], atol=1e-4)
