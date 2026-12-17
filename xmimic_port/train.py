"""Main XMimic JAX/XLA training & real-sim evaluation script for Virtuoso 146-DoF Piano.

Follows XMimic's execution architecture (`third_party/xmimic/xmimic/single_gpu.py`):
  1. AOT-compile warmup & chunk programs before starting the training clock.
  2. Freeze Python GC (`gc.collect(); gc.freeze()`) so host never stalls GPU.
  3. Run compiled warmup (contact-inducing collection + WM warmup).
  4. Dispatch chunk k+1 on GPU while logging & evaluating chunk k (full-song
     deterministic real-sim Note F1 in `ThinPianoPhysics` on `assets/virtuoso_146dof.xml`).
  5. Record exact compile time, warmup time, it/s, env-steps/s, time-to-F1 milestones
     (0.50 / 0.70 / 0.80 / 0.85+), per-key recall, and save best/latest checkpoints
     under `out_dir`.
"""

from __future__ import annotations

import concurrent.futures
import dataclasses
import gc
import json
import os
import time
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from . import nets
from .config import XMimicPianoConfig, parse_args
from .trainer import XMimicPianoTrainer


def save_policy_npz(path: Path, pi_pair: tuple[dict[str, Any], dict[str, Any]], meta: dict[str, Any]) -> None:
    """Save policy parameters + running normalizer buffers as a portable `.npz`."""
    pi_params, pi_bufs = jax.device_get(pi_pair)
    flat: dict[str, Any] = {}
    for branch, layers in pi_params.items():
        for i, layer in enumerate(layers):
            for k, v in layer.items():
                flat[f"params.{branch}.{i}.{k}"] = np.asarray(v, dtype=np.float32)
    for norm_name, norm_d in pi_bufs.items():
        for k, v in norm_d.items():
            flat[f"bufs.{norm_name}.{k}"] = np.asarray(v, dtype=np.float32)
    flat["meta"] = np.asarray(json.dumps(meta))
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **flat)
    os.replace(tmp, path)


def load_policy_npz(path: Path, template_pair: tuple[dict[str, Any], dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]]:
    data = np.load(path, allow_pickle=False)
    pi_params_t, pi_bufs_t = template_pair
    pi_params = {}
    for branch, layers in pi_params_t.items():
        new_layers = []
        for i, layer in enumerate(layers):
            new_layers.append({k: jnp.asarray(data[f"params.{branch}.{i}.{k}"], dtype=jnp.float32) for k in layer})
        pi_params[branch] = new_layers
    pi_bufs = {}
    for norm_name, norm_d in pi_bufs_t.items():
        pi_bufs[norm_name] = {k: jnp.asarray(data[f"bufs.{norm_name}.{k}"], dtype=jnp.float32) for k in norm_d}
    return pi_params, pi_bufs


def main(cfg: XMimicPianoConfig) -> None:
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.jsonl"
    summary_path = out_dir / "summary.json"
    (out_dir / "config.json").write_text(json.dumps(dataclasses.asdict(cfg), indent=2), encoding="utf-8")

    t_setup = time.perf_counter()
    trainer = XMimicPianoTrainer(cfg)
    consts, carry = trainer.init(jax.random.PRNGKey(cfg.seed))

    if cfg.resume_ckpt:
        loaded_pi, loaded_pi_b = load_policy_npz(Path(cfg.resume_ckpt), (carry["pi"], carry["pi_b"]))
        carry["pi"] = loaded_pi
        carry["pi_b"] = loaded_pi_b
        carry["avg"] = jax.tree.map(jnp.copy, (loaded_pi, loaded_pi_b))
        print(f"Resumed policy weights from {cfg.resume_ckpt}", flush=True)

    jax.block_until_ready(carry)
    setup_s = time.perf_counter() - t_setup

    n_wm = nets.count_params(carry["wm"])
    n_pi = nets.count_params(carry["pi"])
    n_v = nets.count_params(carry["critic"])
    print(
        f"Setup {setup_s:.1f}s | devices={jax.devices()} | song={trainer.song_summary['name']} "
        f"({trainer.song_len} steps, {trainer.song_summary['num_notes']} notes) | "
        f"params: WM={n_wm/1e6:.2f}M, Pi({cfg.policy_arch})={n_pi/1e6:.2f}M, V={n_v/1e6:.2f}M | "
        f"envs={cfg.num_envs}, rollout={cfg.rollout_steps}, chunk={cfg.chunk_size}, opt={cfg.optimizer}",
        flush=True,
    )

    # AOT compile warmup, chunk, and evaluator in parallel before starting training clock (XMimic compile_all)
    t_comp = time.perf_counter()
    warm_jit = trainer.make_warmup()
    chunk_jit = trainer.make_chunk(cfg.chunk_size)
    eval_jit = trainer.make_evaluator()

    carry_aval = jax.eval_shape(warm_jit, consts, carry)[0]
    lowered = (
        warm_jit.lower(consts, carry),
        chunk_jit.lower(consts, carry_aval),
        eval_jit.lower(consts, (carry["pi"], carry["pi_b"])),
    )
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        futs = [pool.submit(lw.compile) for lw in lowered]
        warm_compiled, chunk_compiled, eval_compiled = [f.result() for f in futs]
    compile_s = time.perf_counter() - t_comp
    print(f"AOT compile: {compile_s:.1f}s (warmup + {cfg.chunk_size}-iter chunk + {trainer.song_len}-step real-sim eval)", flush=True)

    # Freeze GC before training clock starts (XMimic runtime.freeze_gc)
    gc.collect()
    gc.freeze()

    t_train_start = time.perf_counter()
    carry, w_stats = warm_compiled(consts, carry)
    jax.block_until_ready(w_stats)
    warmup_s = time.perf_counter() - t_train_start
    w_stats_np = {k: float(jax.device_get(v)) for k, v in w_stats.items()}
    print(
        f"Warmup {warmup_s:.1f}s ({cfg.warmup_collect_steps}x{cfg.num_envs} steps + {cfg.warmup_wm_updates} WM updates) | "
        f"wm {w_stats_np['warmup_wm_start']:.1f} -> {w_stats_np['warmup_wm_end']:.2f} "
        f"(p_key={w_stats_np['warmup_wm_p_key']:.4f}, tip={w_stats_np['warmup_wm_x_tip']:.3f}) | "
        f"max_p={w_stats_np['warmup_max_p']:.3f}, pressed/step={w_stats_np['warmup_pressed']:.2f}",
        flush=True,
    )

    with metrics_path.open("a", encoding="utf-8") as mf:
        mf.write(
            json.dumps(
                {
                    "phase": "setup_warmup",
                    "setup_s": setup_s,
                    "compile_s": compile_s,
                    "warmup_s": warmup_s,
                    **w_stats_np,
                }
            )
            + "\n"
        )

    best_f1 = -1.0
    best_eval: dict[str, Any] = {}
    milestones: dict[str, dict[str, float]] = {}
    milestone_targets = (0.50, 0.70, 0.80, 0.85, 0.90)

    t_loop_start = time.perf_counter()
    total_chunks = max(1, (cfg.iterations + cfg.chunk_size - 1) // cfg.chunk_size)
    eval_total_s = 0.0
    iters_done = 0

    for chunk_idx in range(total_chunks):
        t_ch = time.perf_counter()
        carry, st, avg_copy, live_copy = chunk_compiled(consts, carry)
        jax.block_until_ready(st)
        chunk_s = time.perf_counter() - t_ch

        iters_done += cfg.chunk_size
        st_np = {k: np.asarray(jax.device_get(v)) for k, v in st.items()}
        it_per_s = cfg.chunk_size / max(chunk_s, 1e-6)
        env_steps_per_s = (cfg.chunk_size * cfg.rollout_steps * cfg.num_envs) / max(chunk_s, 1e-6)
        train_wall_s = (time.perf_counter() - t_train_start) - eval_total_s

        # Real-sim deterministic full-song evaluation (exact same XML + IK + compute_note_f1)
        t_ev = time.perf_counter()
        ev_avg = trainer.evaluate_policy_pair(eval_compiled, consts, avg_copy)
        ev_live = (
            trainer.evaluate_policy_pair(eval_compiled, consts, live_copy)
            if (cfg.pi_ema > 0.0 and cfg.eval_both)
            else ev_avg
        )
        ev_s = time.perf_counter() - t_ev
        eval_total_s += ev_s

        if ev_avg["eval_f1"] >= ev_live["eval_f1"]:
            ev_best_here = ev_avg
            ev_tag = "ema"
            best_pair_here = avg_copy
        else:
            ev_best_here = ev_live
            ev_tag = "live"
            best_pair_here = live_copy

        cur_f1 = ev_best_here["eval_f1"]
        for m_val in milestone_targets:
            m_key = f"f1_{m_val:.2f}"
            if m_key not in milestones and cur_f1 >= m_val:
                milestones[m_key] = {
                    "iter": iters_done,
                    "train_wall_s": round(train_wall_s, 2),
                    "total_wall_s": round(time.perf_counter() - t_train_start, 2),
                    "sim_steps": int(st_np["sim_steps"][-1]),
                    "f1": round(cur_f1, 4),
                }

        is_new_best = cur_f1 > best_f1
        if is_new_best:
            best_f1 = cur_f1
            best_eval = {
                "iter": iters_done,
                "source": ev_tag,
                "train_wall_s": round(train_wall_s, 2),
                **ev_best_here,
            }
            save_policy_npz(
                out_dir / "best_policy.npz",
                best_pair_here,
                {"iter": iters_done, "eval": best_eval, "config": dataclasses.asdict(cfg)},
            )

        save_policy_npz(
            out_dir / "latest_policy.npz",
            avg_copy,
            {"iter": iters_done, "eval_ema": ev_avg, "eval_live": ev_live, "config": dataclasses.asdict(cfg)},
        )

        row = {
            "iter": iters_done,
            "train_wall_min": round(train_wall_s / 60.0, 3),
            "total_wall_min": round((time.perf_counter() - t_train_start) / 60.0, 3),
            "chunk_s": round(chunk_s, 3),
            "eval_s": round(ev_s, 3),
            "it_per_s": round(it_per_s, 2),
            "env_steps_per_s": round(env_steps_per_s, 0),
            "sim_steps": int(st_np["sim_steps"][-1]),
            "wm_loss": float(st_np["wm_loss"][-1]),
            "wm_mse_p_key": float(st_np["wm_mse_p_key"][-1]),
            "wm_mse_x_tip": float(st_np["wm_mse_x_tip"][-1]),
            "policy_return": float(st_np["policy_return"][-1]),
            "imag_r": float(st_np["imag_r"][-1]),
            "imag_missed": float(st_np["imag_missed"][-1]),
            "imag_wrong": float(st_np["imag_wrong"][-1]),
            "imag_tip": float(st_np["imag_tip"][-1]),
            "v_loss": float(st_np["v_loss"][-1]),
            "pi_gn": float(np.mean(st_np["pi_gn"])),
            "pi_lr": float(st_np["pi_lr"][-1]),
            "w_tip": float(st_np["w_tip"][-1]),
            "rollout_r": float(np.mean(st_np["rollout_r"])),
            "nonfinite": int(st_np["nonfinite"][-1]),
            "eval_f1": round(cur_f1, 4),
            "eval_source": ev_tag,
            "eval_f1_ema": round(ev_avg["eval_f1"], 4),
            "eval_f1_live": round(ev_live["eval_f1"], 4),
            "eval_precision": round(ev_best_here["eval_precision"], 4),
            "eval_recall": round(ev_best_here["eval_recall"], 4),
            "eval_onset_f1": round(ev_best_here["eval_onset_f1"], 4),
            "eval_reward": round(ev_best_here["eval_reward"], 2),
            "best_f1": round(best_f1, 4),
        }
        with metrics_path.open("a", encoding="utf-8") as mf:
            mf.write(json.dumps(row) + "\n")

        star = " *BEST*" if is_new_best else ""
        print(
            f"it {iters_done:4d} | {row['train_wall_min']:.2f}m | {it_per_s:5.2f} it/s ({env_steps_per_s/1e3:5.1f}k sps) | "
            f"wm {row['wm_loss']:5.2f} (p={row['wm_mse_p_key']:.3f} tip={row['wm_mse_x_tip']:.2f}) | "
            f"ret {row['policy_return']:6.1f} v {row['v_loss']:5.2f} | "
            f"F1={cur_f1:.4f}({ev_tag}: P={row['eval_precision']:.3f} R={row['eval_recall']:.3f} on={row['eval_onset_f1']:.3f} | "
            f"ema={row['eval_f1_ema']:.4f} live={row['eval_f1_live']:.4f}) [ev {ev_s:.2f}s]{star}",
            flush=True,
        )

        # Print per-key recall periodically or on strong new bests
        if is_new_best and cur_f1 >= 0.60:
            pkr = ev_best_here["per_key_recall"]
            pkr_str = " ".join(f"k{k}:{v:.2f}" for k, v in sorted(pkr.items()))
            print(f"   per-key recall ({len(pkr)} keys): {pkr_str}", flush=True)

        if cfg.max_minutes > 0 and (time.perf_counter() - t_train_start) / 60.0 >= cfg.max_minutes:
            print(f"Reached max_minutes={cfg.max_minutes}, stopping.", flush=True)
            break
        if cfg.target_f1 > 0 and best_f1 >= cfg.target_f1:
            print(f"Reached target_f1={cfg.target_f1} (best_f1={best_f1:.4f})!", flush=True)
            break

    total_loop_s = time.perf_counter() - t_loop_start
    pure_train_s = total_loop_s - eval_total_s
    final_summary = {
        "setup_s": round(setup_s, 2),
        "compile_s": round(compile_s, 2),
        "warmup_s": round(warmup_s, 2),
        "pure_train_s": round(pure_train_s, 2),
        "eval_total_s": round(eval_total_s, 2),
        "iters_done": iters_done,
        "avg_it_per_s": round(iters_done / max(pure_train_s, 1e-6), 2),
        "avg_env_steps_per_s": round((iters_done * cfg.rollout_steps * cfg.num_envs) / max(pure_train_s, 1e-6), 0),
        "best_f1": round(best_f1, 4),
        "best_eval": best_eval,
        "milestones": milestones,
        "config": dataclasses.asdict(cfg),
    }
    summary_path.write_text(json.dumps(final_summary, indent=2), encoding="utf-8")
    print(f"\n=== DONE | best_f1={best_f1:.4f} | avg {final_summary['avg_it_per_s']:.2f} it/s "
          f"({final_summary['avg_env_steps_per_s']:,.0f} env-steps/s) | summary -> {summary_path} ===", flush=True)


if __name__ == "__main__":
    main(parse_args())
