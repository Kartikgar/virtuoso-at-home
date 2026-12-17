"""Verification tests for music pipeline, Note F1, and differentiable Virtuoso rewards."""
from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F


def _import_music_and_rewards():
    from virtuoso_sharpa import spec
    from virtuoso_sharpa.music.song import SongData, compute_note_f1, load_twinkle_twinkle
    from virtuoso_sharpa.rl.rewards import compute_virtuoso_reward, update_was_pressed

    return spec, SongData, load_twinkle_twinkle, compute_note_f1, compute_virtuoso_reward, update_was_pressed


def test_twinkle_twinkle_loads_with_bimanual_fingerings(key_press_pos: torch.Tensor, device: str):
    spec, SongData, load_twinkle_twinkle, *_ = _import_music_and_rewards()

    song = load_twinkle_twinkle(key_press_pos=key_press_pos, device=device)
    assert isinstance(song, SongData)

    T = song.due_keys.shape[0]
    assert T >= 100, f"Expected a full musical piece (>=2s at 50Hz), got T={T}"
    assert song.due_keys.shape == (T, spec.NUM_KEYS)
    assert song.sustain.shape == (T,)
    assert song.held_keys.shape == (T, spec.NUM_KEYS)
    assert song.note_onset.shape == (T, spec.NUM_KEYS)
    assert song.fingertip_key_idx.shape == (T, spec.NUM_FINGERTIPS)
    assert song.fingertip_active.shape == (T, spec.NUM_FINGERTIPS)
    assert song.fingertip_target_pos.shape == (T, spec.NUM_FINGERTIPS, 3)

    # Non-empty notes & binary values
    assert song.due_keys.sum().item() > 50, "TwinkleTwinkleRousseau has too few active key-frames"
    assert torch.all((song.due_keys == 0) | (song.due_keys == 1))
    assert torch.all((song.held_keys == 0) | (song.held_keys == 1))

    # Held keys invariant: held at t => due at t and due at t-1
    assert song.held_keys[0].sum().item() == 0, "held_keys at t=0 should be all zeros"
    due_prev_and_curr = (song.due_keys[1:] > 0.5) & (song.due_keys[:-1] > 0.5)
    assert torch.all(song.held_keys[1:] <= due_prev_and_curr.float()), (
        "held_keys is True where key was not due at both t-1 and t"
    )

    # Bimanual fingerings across BOTH hands (L=0..4, R=5..9)
    left_active = (song.fingertip_key_idx[:, :5] >= 0).sum().item()
    right_active = (song.fingertip_key_idx[:, 5:] >= 0).sum().item()
    assert left_active > 0, "Left hand (fingers 0..4) has no assigned notes in TwinkleTwinkleRousseau"
    assert right_active > 0, "Right hand (fingers 5..9) has no assigned notes in TwinkleTwinkleRousseau"

    # Valid key indices
    valid_mask = song.fingertip_key_idx >= 0
    assert torch.all(song.fingertip_key_idx[valid_mask] < spec.NUM_KEYS)
    assert torch.all(song.fingertip_key_idx[~valid_mask] == -1)
    assert torch.equal(valid_mask.float(), song.fingertip_active)

    # Target positions match key_press_pos where active, zero where inactive
    active_idx = song.fingertip_key_idx[valid_mask]
    expected_pos = key_press_pos[active_idx]
    assert torch.allclose(song.fingertip_target_pos[valid_mask], expected_pos, atol=1e-5)
    assert torch.allclose(
        song.fingertip_target_pos[~valid_mask],
        torch.zeros_like(song.fingertip_target_pos[~valid_mask]),
        atol=1e-6,
    )


def test_song_lookahead_and_step_targets(key_press_pos: torch.Tensor, device: str):
    spec, _, load_twinkle_twinkle, *_ = _import_music_and_rewards()
    song = load_twinkle_twinkle(key_press_pos=key_press_pos, device=device)
    T = song.due_keys.shape[0]

    # Include boundary steps (0, middle, T-1, and beyond T if clamped)
    step_idx = torch.tensor([0, 10, T // 2, T - 1], dtype=torch.long, device=device)
    future_keys, future_tips = song.get_lookahead(step_idx)
    assert future_keys.shape == (4, spec.KEY_LOOKAHEAD_FRAMES * spec.NUM_KEYS)
    assert future_tips.shape == (4, spec.TIP_LOOKAHEAD_FRAMES * spec.NUM_FINGERTIPS * 4)
    assert torch.isfinite(future_keys).all()
    assert torch.isfinite(future_tips).all()

    targets = song.get_step_targets(step_idx)
    for k in ("due_keys", "held_keys", "note_onset", "fingertip_active", "fingertip_target_pos", "sustain"):
        assert k in targets, f"Missing '{k}' in get_step_targets()"
    assert targets["due_keys"].shape == (4, spec.NUM_KEYS)
    assert targets["fingertip_target_pos"].shape == (4, spec.NUM_FINGERTIPS, 3)


def test_compute_note_f1(device: str):
    _, _, _, compute_note_f1, *_ = _import_music_and_rewards()

    T, K = 100, 88
    due = torch.zeros(T, K, device=device)
    due[10:30, 39] = 1.0  # C4
    due[20:40, 46] = 1.0  # G4

    # 1. Exact ground truth -> 1.0
    exact = compute_note_f1(due.clone(), due, threshold=0.5)
    assert exact["f1"] == pytest.approx(1.0, abs=1e-6)
    assert exact["precision"] == pytest.approx(1.0, abs=1e-6)
    assert exact["recall"] == pytest.approx(1.0, abs=1e-6)

    # 2. All zeros -> 0.0
    zeros = compute_note_f1(torch.zeros_like(due), due, threshold=0.5)
    assert zeros["f1"] == pytest.approx(0.0, abs=1e-6)
    assert zeros["recall"] == pytest.approx(0.0, abs=1e-6)

    # 3. Partial match: only C4 pressed (20 TP, 20 FN, 0 FP -> P=1.0, R=0.5, F1=2/3)
    partial = torch.zeros_like(due)
    partial[10:30, 39] = 0.8
    res_p = compute_note_f1(partial, due, threshold=0.5)
    assert res_p["precision"] == pytest.approx(1.0, abs=1e-5)
    assert res_p["recall"] == pytest.approx(0.5, abs=1e-5)
    assert res_p["f1"] == pytest.approx(2.0 / 3.0, abs=1e-5)

    # 4. Extra wrong keys pressed: C4 + G4 + 40 FP -> P=0.5, R=1.0, F1=2/3
    fp_traj = due.clone() * 0.9
    fp_traj[50:90, 20] = 0.9
    res_fp = compute_note_f1(fp_traj, due, threshold=0.5)
    assert res_fp["precision"] == pytest.approx(0.5, abs=1e-5)
    assert res_fp["recall"] == pytest.approx(1.0, abs=1e-5)
    assert res_fp["f1"] == pytest.approx(2.0 / 3.0, abs=1e-5)


def _blank_targets(B: int, device: str) -> dict[str, torch.Tensor]:
    return {
        "due_keys": torch.zeros(B, 88, device=device),
        "held_keys": torch.zeros(B, 88, device=device),
        "note_onset": torch.zeros(B, 88, dtype=torch.bool, device=device),
        "fingertip_active": torch.zeros(B, 10, device=device),
        "fingertip_target_pos": torch.zeros(B, 10, 3, device=device),
        "sustain": torch.zeros(B, device=device),
    }


def test_reward_seven_terms_exact_values(device: str):
    spec, _, _, _, compute_virtuoso_reward, _ = _import_music_and_rewards()
    B = 2
    p0 = torch.zeros(B, 88, device=device)
    v0 = torch.zeros(B, 88, device=device)
    x0 = torch.zeros(B, 10, 3, device=device)
    a0 = torch.zeros(B, spec.ACTION_DIM, device=device)

    # 1. Missed key (w = -1.0): sum_{due} ((1 - p)^2 + 2 * relu(1.03 - p))
    t = _blank_targets(B, device)
    t["due_keys"][:, 39] = 1.0
    p = p0.clone()
    p[0, 39] = 0.5  # (0.5)^2 + 2 * 0.53 = 1.31 -> -1.31
    p[1, 39] = 1.05  # (0.05)^2 + 2 * 0.0 = 0.0025 -> -0.0025
    rew, comps = compute_virtuoso_reward(p, v0, x0, a0, a0, t)
    assert rew[0].item() == pytest.approx(-1.31, rel=1e-4, abs=1e-4)
    assert rew[1].item() == pytest.approx(-0.0025, rel=1e-4, abs=1e-4)

    # 2. Wrong key (w = -1.0): sum_{other} (p^2 + 0.5 * relu(p - 0.3))
    t = _blank_targets(B, device)
    p = p0.clone()
    p[0, 10] = 0.2  # 0.04 -> -0.04
    p[1, 10] = 0.8  # 0.64 + 0.5*0.5 = 0.89 -> -0.89
    rew, _ = compute_virtuoso_reward(p, v0, x0, a0, a0, t)
    assert rew[0].item() == pytest.approx(-0.04, rel=1e-4, abs=1e-4)
    assert rew[1].item() == pytest.approx(-0.89, rel=1e-4, abs=1e-4)

    # 3. Key bounce (w = -0.5): sum_{held} relu(-v_j)
    t = _blank_targets(B, device)
    t["due_keys"][:, 39] = 1.0
    t["held_keys"][:, 39] = 1.0
    p = p0.clone()
    p[:, 39] = 1.03  # zero missed-key relu; tiny (0.03)^2 = 0.0009
    v = v0.clone()
    v[0, 39] = -2.0  # bounce penalty = -0.5 * 2.0 = -1.0
    v[1, 39] = +2.0  # no bounce
    rew, _ = compute_virtuoso_reward(p, v, x0, a0, a0, t)
    assert (rew[0] - rew[1]).item() == pytest.approx(-1.0, rel=1e-4, abs=1e-4)

    # 4. Restrike (w = -1.0): sum_{lifted_mid_note} relu(v_j)
    t = _blank_targets(B, device)
    t["due_keys"][:, 39] = 1.0
    t["held_keys"][:, 39] = 1.0
    p = p0.clone()
    p[:, 39] = 0.1  # lifted below 0.5
    v = v0.clone()
    v[0, 39] = +3.0  # restriking while lifted -> strong negative penalty (~ -3.0)
    v[1, 39] = 0.0   # not restriking
    was_pressed = torch.zeros(B, 88, dtype=torch.bool, device=device)
    was_pressed[:, 39] = True
    rew_pressed, _ = compute_virtuoso_reward(p, v, x0, a0, a0, t, was_pressed_mask=was_pressed)
    rew_unpressed, _ = compute_virtuoso_reward(p, v, x0, a0, a0, t, was_pressed_mask=torch.zeros_like(was_pressed))
    # Restrike penalty should strongly penalize b=0 when was_pressed=True (near -3.0), vs 0 when was_pressed=False
    diff_restrike = (rew_pressed[0] - rew_pressed[1]).item()
    assert diff_restrike < -2.5, f"Expected restrike penalty near -3.0, got {diff_restrike}"
    assert (rew_unpressed[0] - rew_unpressed[1]).item() == pytest.approx(0.0, abs=1e-4)

    # 5. Fingertip tracking (w = -0.2): sum_{active_f} huber(dist, delta=0.01)
    t = _blank_targets(B, device)
    t["fingertip_active"][:, 0] = 1.0
    t["fingertip_target_pos"][:, 0, :] = 0.0
    x = x0.clone()
    x[0, 0, 0] = 0.005  # inside quadratic region (< 0.01)
    x[1, 0, 0] = 0.05   # linear region (> 0.01)
    rew, _ = compute_virtuoso_reward(p0, v0, x, a0, a0, t)
    expected_0 = -0.2 * F.huber_loss(torch.tensor(0.005), torch.tensor(0.0), delta=0.01, reduction="sum").item()
    expected_1 = -0.2 * F.huber_loss(torch.tensor(0.05), torch.tensor(0.0), delta=0.01, reduction="sum").item()
    assert rew[0].item() == pytest.approx(expected_0, rel=1e-3, abs=1e-6)
    assert rew[1].item() == pytest.approx(expected_1, rel=1e-3, abs=1e-6)

    # 6 & 7. Action rate (w = -0.05) + Action jitter (w = -0.3, huber delta=0.02)
    t = _blank_targets(B, device)
    a = a0.clone()
    a[0, 0] = 0.01  # da = 0.01
    a[1, 0] = 0.10  # da = 0.10
    rew, _ = compute_virtuoso_reward(p0, v0, x0, a, a0, t)
    exp_a0 = -0.05 * (0.01 ** 2) - 0.3 * F.huber_loss(torch.tensor(0.01), torch.tensor(0.0), delta=0.02, reduction="sum").item()
    exp_a1 = -0.05 * (0.10 ** 2) - 0.3 * F.huber_loss(torch.tensor(0.10), torch.tensor(0.0), delta=0.02, reduction="sum").item()
    assert rew[0].item() == pytest.approx(exp_a0, rel=1e-3, abs=1e-6)
    assert rew[1].item() == pytest.approx(exp_a1, rel=1e-3, abs=1e-6)


def test_reward_gradients_finite_and_nonzero_including_zero_boundaries(device: str):
    spec, _, _, _, compute_virtuoso_reward, _ = _import_music_and_rewards()
    B = 4
    t = _blank_targets(B, device)
    t["due_keys"][:, 39] = 1.0
    t["held_keys"][:, 39] = 1.0
    t["fingertip_active"][:, :2] = 1.0
    t["fingertip_target_pos"][:, 0, :] = torch.tensor([0.1, 0.2, 0.3], device=device)
    t["fingertip_target_pos"][:, 1, :] = torch.tensor([0.0, 0.0, 0.0], device=device)

    # Non-zero inputs -> finite, non-zero grads wrt p_key, v_key, x_tip, action
    p = torch.full((B, 88), 0.4, device=device, requires_grad=True)
    v = torch.full((B, 88), -0.5, device=device, requires_grad=True)
    x = torch.zeros((B, 10, 3), device=device, requires_grad=True)
    a = torch.full((B, spec.ACTION_DIM), 0.1, device=device, requires_grad=True)
    prev_a = torch.zeros((B, spec.ACTION_DIM), device=device)
    was_pressed = torch.ones((B, 88), dtype=torch.bool, device=device)

    rew, _ = compute_virtuoso_reward(p, v, x, a, prev_a, t, was_pressed_mask=was_pressed)
    loss = -rew.sum()
    loss.backward()

    for name, tensor in [("p_key", p), ("v_key", v), ("x_tip", x), ("action", a)]:
        assert tensor.grad is not None, f"No gradient for {name}"
        assert torch.isfinite(tensor.grad).all(), f"Non-finite gradient for {name}"
        assert tensor.grad.abs().sum().item() > 0, f"Zero gradient for {name}"

    # Zero-distance & zero-delta boundary -> MUST remain finite (no 0/0 NaN in sqrt!)
    p_z = torch.zeros((B, 88), device=device, requires_grad=True)
    v_z = torch.zeros((B, 88), device=device, requires_grad=True)
    x_z = t["fingertip_target_pos"].clone().detach().requires_grad_(True)
    a_z = torch.zeros((B, spec.ACTION_DIM), device=device, requires_grad=True)
    prev_a_z = torch.zeros((B, spec.ACTION_DIM), device=device)

    rew_z, _ = compute_virtuoso_reward(p_z, v_z, x_z, a_z, prev_a_z, t, was_pressed_mask=was_pressed)
    (-rew_z.sum()).backward()
    for name, tensor in [("p_key", p_z), ("v_key", v_z), ("x_tip", x_z), ("action", a_z)]:
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad).all(), f"NaN/Inf gradient at zero boundary for {name}"


def test_update_was_pressed_latching_and_onset_reset(device: str):
    _, _, _, _, _, update_was_pressed = _import_music_and_rewards()
    B = 2
    was = torch.zeros(B, 88, dtype=torch.bool, device=device)
    onset = torch.zeros(B, 88, dtype=torch.bool, device=device)
    p = torch.zeros(B, 88, device=device)

    # Press key 39 above 0.5 -> latched True
    p[:, 39] = 0.8
    was = update_was_pressed(was, p, onset)
    assert was[:, 39].all()

    # Lift key 39 mid-note (no onset) -> stays True
    p[:, 39] = 0.1
    was = update_was_pressed(was, p, onset)
    assert was[:, 39].all()

    # New note onset on key 39 while unpressed -> resets to False
    onset[:, 39] = True
    was = update_was_pressed(was, p, onset)
    assert not was[:, 39].any()


def test_rondo_alla_turca_loads_via_load_song(key_press_pos: torch.Tensor, device: str):
    from virtuoso_sharpa import spec
    from virtuoso_sharpa.music.song import SongData, load_song

    song = load_song("rondo_alla_turca", key_press_pos=key_press_pos, device=device)
    assert isinstance(song, SongData)
    T = song.due_keys.shape[0]
    assert T == 1600, f"Expected 1600 steps (32.0s @ 50Hz), got T={T}"
    assert song.due_keys.shape == (T, spec.NUM_KEYS)
    assert song.fingertip_key_idx.shape == (T, spec.NUM_FINGERTIPS)
    assert (song.fingertip_key_idx[:, :5] >= 0).sum().item() > 0, "Left hand has no notes in Rondo Alla Turca"
    assert (song.fingertip_key_idx[:, 5:] >= 0).sum().item() > 0, "Right hand has no notes in Rondo Alla Turca"
    fk, ft = song.get_lookahead(torch.tensor([0, T // 2, T - 1], dtype=torch.long, device=device))
    assert fk.shape == (3, spec.KEY_LOOKAHEAD_FRAMES * spec.NUM_KEYS)
    assert ft.shape == (3, spec.TIP_LOOKAHEAD_FRAMES * spec.NUM_FINGERTIPS * 4)
    assert torch.isfinite(fk).all() and torch.isfinite(ft).all()
