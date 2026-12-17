#!/usr/bin/env python3
"""CLI entrypoint to train a Virtuoso-Sharpa piano policy on TwinkleTwinkleRousseau.

Example usage:
  # Fast smoke test:
  python scripts/train.py --num-envs 64 --wm-batch 64 --policy-batch 64 \
      --wm-warmup 10 --warmup-collect-steps 16 --max-iters 5 --eval-interval 5

  # Full Virtuoso training (2,048 parallel MJWarp worlds, target Note F1 >= 0.85):
  python scripts/train.py --device cuda:0 --target-f1 0.85 --max-minutes 30
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch

from virtuoso_sharpa.env.mjwarp_env import VirtuosoMJWarpEnv
from virtuoso_sharpa.music import song as song_mod
from virtuoso_sharpa.rl.trainer import VirtuosoTrainer
from virtuoso_sharpa.spec import VirtuosoConfig


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Virtuoso-Sharpa differentiable world-model RL policy.")
    p.add_argument("--song", type=str, default="twinkle_twinkle", help="Song name (e.g. twinkle_twinkle, rondo_alla_turca).")
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--xml-path", type=str, default="assets/virtuoso_146dof.xml")
    p.add_argument("--metadata-path", type=str, default="assets/scene_metadata.json")

    # Parallel env & buffer
    p.add_argument("--num-envs", type=int, default=2048)
    p.add_argument("--buffer-steps", type=int, default=1000)
    p.add_argument("--rollout-steps", type=int, default=16)
    p.add_argument("--max-episode-steps", type=int, default=500)

    # World model & RL hyperparams
    p.add_argument("--K", type=int, default=10, help="World-model autoregressive rollout horizon.")
    p.add_argument("--H", type=int, default=32, help="Imagined BPTT policy rollout horizon.")
    p.add_argument("--wm-batch", type=int, default=1536)
    p.add_argument("--wm-updates", type=int, default=4)
    p.add_argument("--wm-warmup", type=int, default=240)
    p.add_argument("--warmup-collect-steps", type=int, default=48)
    p.add_argument("--policy-batch", type=int, default=2048)
    p.add_argument("--wm-lr", type=float, default=2e-4)
    p.add_argument("--policy-lr", type=float, default=2e-4)
    p.add_argument("--critic-lr", type=float, default=2e-4)
    p.add_argument("--gamma", type=float, default=0.98)
    p.add_argument("--lam", type=float, default=0.95)
    p.add_argument("--action-ema", type=float, default=0.5)
    p.add_argument("--noise-finger", type=float, default=0.05)
    p.add_argument("--noise-palm", type=float, default=0.01)

    # Loop & stopping
    p.add_argument("--max-iters", type=int, default=1000)
    p.add_argument("--max-minutes", type=float, default=30.0)
    p.add_argument("--eval-interval", type=int, default=25)
    p.add_argument("--target-f1", type=float, default=0.85)
    p.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    p.add_argument("--log-dir", type=str, default="logs")
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--warmstart-wm", type=str, default=None, help="Load only song-agnostic World Model weights from a checkpoint.")

    # Runtime options
    p.add_argument("--no-bf16", action="store_true", help="Disable bfloat16 autocast.")
    p.add_argument("--compile", action="store_true", help="Enable torch.compile on MLP backbones.")
    p.add_argument("--critic-minibatches", type=int, default=4)
    p.add_argument("--critic-huber-delta", type=float, default=1.0)
    p.add_argument("--tip-track-weight", type=float, default=None, help="Override fingertip_tracking weight in imagined BPTT.")
    p.add_argument("--tip-track-end", type=float, default=None, help="Optional end value to linearly anneal tip-track-weight toward.")
    p.add_argument("--tip-track-anneal-iters", type=int, default=250)
    p.add_argument("--wrong-key-weight", type=float, default=None, help="Override wrong_key weight in imagined BPTT.")
    p.add_argument("--missed-key-weight", type=float, default=None, help="Override missed_key weight in imagined BPTT.")
    p.add_argument("--xy-tip-weight", type=float, default=0.0, help="Horizontal XY-only fingertip alignment weight in BPTT.")
    p.add_argument("--policy-ema-decay", type=float, default=0.0, help="EMA weight averaging decay for policy evaluation.")
    p.add_argument("--endpoint-start-frac", type=float, default=0.0, help="Fraction of BPTT starts focused on song start/end.")
    p.add_argument("--explore-cohort", type=float, default=0.0, help="Fraction of envs with broad outer-key wrist exploration.")
    p.add_argument("--active-key-boost", type=float, default=0.0, help="Extra weight on active/moving keys in WM loss.")
    return p.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    # Enable TF32 for Blackwell / Ampere FP32 matmul throughput
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    cfg = VirtuosoConfig(
        H=args.H,
        K=args.K,
        gamma=args.gamma,
        lam=args.lam,
        num_envs=args.num_envs,
        buffer_steps=args.buffer_steps,
        max_episode_steps=args.max_episode_steps,
        rollout_steps=args.rollout_steps,
        wm_batch=args.wm_batch,
        wm_updates=args.wm_updates,
        wm_warmup=args.wm_warmup,
        wm_lr=args.wm_lr,
        policy_batch=args.policy_batch,
        policy_lr=args.policy_lr,
        critic_lr=args.critic_lr,
        action_ema=args.action_ema,
        noise_finger=args.noise_finger,
        noise_palm=args.noise_palm,
        target_f1=args.target_f1,
        eval_interval=args.eval_interval,
        device=args.device,
        seed=args.seed,
        xml_path=args.xml_path,
        metadata_path=args.metadata_path,
    )

    meta_path = Path(cfg.metadata_path)
    with meta_path.open("r", encoding="utf-8") as f:
        meta = json.load(f)

    key_press_pos = torch.tensor(meta["key_press_pos"], dtype=torch.float32, device=cfg.device)
    key_is_black = torch.tensor(meta["key_is_black"], dtype=torch.float32, device=cfg.device)

    if hasattr(song_mod, "load_song"):
        song = song_mod.load_song(args.song, key_press_pos=key_press_pos, device=cfg.device)
    elif args.song == "twinkle_twinkle":
        song = song_mod.load_twinkle_twinkle(key_press_pos=key_press_pos, device=cfg.device)
    else:
        raise ValueError(f"Unknown song '{args.song}' and load_song() not available in virtuoso_sharpa.music.song.")
    env = VirtuosoMJWarpEnv(song=song, cfg=cfg, device=cfg.device)

    # Lightweight dedicated single-world eval env so training envs stay undisturbed
    eval_cfg = VirtuosoConfig(**vars(cfg))
    eval_cfg.num_envs = 1
    eval_env = VirtuosoMJWarpEnv(song=song, cfg=eval_cfg, device=cfg.device)

    trainer = VirtuosoTrainer(
        env=env,
        song=song,
        key_press_pos=key_press_pos,
        key_is_black=key_is_black,
        cfg=cfg,
        eval_env=eval_env,
        checkpoint_dir=args.checkpoint_dir,
        log_dir=args.log_dir,
        use_bf16=not args.no_bf16,
        compile_models=args.compile,
        warmup_collect_steps=args.warmup_collect_steps,
        critic_minibatches=args.critic_minibatches,
        critic_huber_delta=args.critic_huber_delta,
        tip_track_weight=args.tip_track_weight,
        tip_track_end=args.tip_track_end,
        tip_track_anneal_iters=args.tip_track_anneal_iters,
        wrong_key_weight=args.wrong_key_weight,
        missed_key_weight=args.missed_key_weight,
        xy_tip_weight=args.xy_tip_weight,
        policy_ema_decay=args.policy_ema_decay,
        endpoint_start_frac=args.endpoint_start_frac,
        explore_cohort=args.explore_cohort,
        active_key_boost=args.active_key_boost,
    )

    wm_counts = trainer.world_model.param_counts()
    print(
        f"[Virtuoso-Sharpa] RobotNet={wm_counts['robot_net']:,} | "
        f"KeyNet={wm_counts['key_net']:,} | "
        f"Policy={trainer.policy.param_count():,} | "
        f"Critic={trainer.critic.param_count():,} | "
        f"envs={cfg.num_envs} | device={cfg.device}",
        flush=True,
    )

    skip_warmup = False
    warmup_mode = "warmup"
    if args.resume is not None:
        trainer.load_checkpoint(args.resume, load_optimizers=False)
        trainer.best_f1 = -1.0
        skip_warmup = False
        warmup_mode = "policy"  # Collect fresh on-policy trajectories with the resumed policy
        print(f"[Resume] Loaded model weights from {args.resume} at iter={trainer.iteration}", flush=True)
    elif args.warmstart_wm is not None:
        wm_ckpt = torch.load(args.warmstart_wm, map_location=cfg.device, weights_only=False)
        trainer.world_model.load_state_dict(wm_ckpt["world_model"])
        print(f"[Warmstart-WM] Loaded song-agnostic World Model from {args.warmstart_wm}", flush=True)

    trainer.train(
        max_iters=args.max_iters,
        max_minutes=args.max_minutes,
        wm_warmup_steps=args.wm_warmup,
        warmup_collect_steps=args.warmup_collect_steps,
        eval_interval=args.eval_interval,
        skip_warmup=skip_warmup,
        warmup_mode=warmup_mode,
    )


if __name__ == "__main__":
    main()
