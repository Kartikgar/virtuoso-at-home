"""End-to-end Phase 2 integration smoke test: MJWarp + ReplayBuffer + Split WM + BPTT Policy/Critic."""
from __future__ import annotations

import pytest
import torch

from tests.conftest import METADATA_PATH, XML_PATH


def test_end_to_end_smoke_training_loop(scene_metadata: dict, device: str, tmp_path):
    """Run a short end-to-end smoke test (20 WM warmup iters + 10 policy iters on small env batch).

    Verifies:
    - WM loss decreases during warmup
    - Policy & Critic weights update with zero NaNs
    - Policy imagined return improves or updates cleanly
    - Deterministic eval returns finite Note F1 metrics
    """
    if not XML_PATH.exists() or not METADATA_PATH.exists():
        pytest.skip("Scene XML/metadata not built yet")

    from virtuoso_sharpa import spec
    from virtuoso_sharpa.env.mjwarp_env import VirtuosoMJWarpEnv
    from virtuoso_sharpa.music.song import load_twinkle_twinkle
    from virtuoso_sharpa.rl.trainer import VirtuosoTrainer

    cfg = spec.VirtuosoConfig(
        num_envs=32,
        buffer_steps=64,
        max_episode_steps=100,
        rollout_steps=8,
        wm_batch=32,
        wm_updates=2,
        wm_warmup=20,
        policy_batch=32,
        H=16,
        K=10,
        device=device,
    )

    key_press_pos = torch.tensor(scene_metadata["key_press_pos"], dtype=torch.float32, device=device)
    key_is_black = torch.tensor(scene_metadata["key_is_black"], dtype=torch.float32, device=device)
    song = load_twinkle_twinkle(key_press_pos=key_press_pos, device=device)
    env = VirtuosoMJWarpEnv(song=song, cfg=cfg, device=device)

    eval_cfg = spec.VirtuosoConfig(**vars(cfg))
    eval_cfg.num_envs = 1
    eval_env = VirtuosoMJWarpEnv(song=song, cfg=eval_cfg, device=device)

    trainer = VirtuosoTrainer(
        env=env,
        song=song,
        key_press_pos=key_press_pos,
        key_is_black=key_is_black,
        cfg=cfg,
        eval_env=eval_env,
        checkpoint_dir=tmp_path / "ckpt",
        log_dir=tmp_path / "logs",
        warmup_collect_steps=20,
    )

    # Snapshot initial policy & critic parameters
    init_policy_params = [p.detach().clone() for p in trainer.policy.parameters()]
    init_critic_params = [p.detach().clone() for p in trainer.critic.parameters()]

    # 1. Warmup: collect + 20 WM updates (logged step-by-step)
    warmup_collect = trainer.collect_rollout(num_steps=20, mode="warmup", update_norms=True)
    assert warmup_collect["rollout_max_p_key"] > 0.5, (
        f"Warmup exploration did not press any keys: max_p_key={warmup_collect['rollout_max_p_key']:.3f}"
    )
    wm_losses = []
    for _ in range(20):
        ws = trainer.update_world_model(num_updates=1)
        assert torch.isfinite(torch.tensor(ws["wm_loss"])), f"Non-finite WM loss: {ws}"
        wm_losses.append(ws["wm_loss"])
    wm_start = wm_losses[0]
    wm_end = wm_losses[-1]
    assert wm_end < wm_start, f"WM warmup loss did not decrease: {wm_start:.4f} -> {wm_end:.4f}"

    # 2. 10 main training iterations
    policy_returns = []
    for _ in range(10):
        rollout_stats = trainer.collect_rollout(num_steps=8, mode="policy", update_norms=True)
        wm_stats = trainer.update_world_model(num_updates=2)
        rl_stats = trainer.update_policy_and_critic()

        for stats in (rollout_stats, wm_stats, rl_stats):
            for k, v in stats.items():
                if isinstance(v, (int, float)):
                    assert torch.isfinite(torch.tensor(float(v))), f"Non-finite metric {k}={v}"
        assert rl_stats["policy_skipped"] == 0.0, "Policy update was skipped due to non-finite grads!"
        policy_returns.append(rl_stats["policy_return"])

    print(
        f"\n[Smoke Test] WM warmup: {wm_start:.4f} -> {wm_end:.4f} | "
        f"Policy imagined return: {policy_returns[0]:.2f} -> {policy_returns[-1]:.2f}"
    )

    # Verify policy & critic weights actually changed and stayed finite
    pol_delta = max((p1 - p0).abs().max().item() for p0, p1 in zip(init_policy_params, trainer.policy.parameters()))
    cri_delta = max((p1 - p0).abs().max().item() for p0, p1 in zip(init_critic_params, trainer.critic.parameters()))
    assert pol_delta > 0.0, "Policy weights did not update!"
    assert cri_delta > 0.0, "Critic weights did not update!"
    for p in list(trainer.policy.parameters()) + list(trainer.critic.parameters()) + list(trainer.world_model.parameters()):
        assert torch.isfinite(p).all(), "NaN/Inf in model weights after smoke training"

    # 3. Deterministic real-sim eval check
    eval_metrics = trainer.evaluate_policy()
    for k in ("eval_precision", "eval_recall", "eval_f1"):
        assert k in eval_metrics, f"Missing '{k}' in trainer.evaluate_policy() output"
        assert 0.0 <= eval_metrics[k] <= 1.0
