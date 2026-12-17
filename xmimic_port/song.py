"""JAX-resident 50 Hz TwinkleTwinkleRousseau score loader, goal lookup table & Note F1 metrics.

100% parity with `virtuoso_sharpa/music/song.py`:
- Loads `assets/songs/twinkle-twinkle-trimmed.mid` with the exact 34-note
  `ROBOPIANIST_TWINKLE_ROUSSEAU_FINGERING` (15L/19R, keys 27..60, 393 steps @ 50 Hz).
- Precomputes `goal_table [T + pad, 1376]` (XMimic `Motion.with_goal_tab` style)
  so policy lookahead gathering is a single coalesced row lookup inside XLA!
- Provides exact `compute_note_f1(p_key_traj, due_keys, threshold=0.5)` and per-key recall.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

import jax.numpy as jnp
import numpy as np

from .config import (
    DT_CTRL,
    KEY_LOOKAHEAD_FRAMES,
    KEY_LOOKAHEAD_STEPS,
    KEY_LOOKAHEAD_STRIDE,
    NUM_FINGERTIPS,
    NUM_KEYS,
    TIP_LOOKAHEAD_FRAMES,
    TIP_LOOKAHEAD_STRIDE,
)

MIDI_A0 = 21
MIDI_C8 = 108

# Exact ground-truth bimanual fingerings from robopianist/music/library.py
ROBOPIANIST_TWINKLE_ROUSSEAU_FINGERING: tuple[int, ...] = (
    1, 9, 5, 0, 3, 6, 3, 8, 4, 5, 4, 8, 3, 6, 4, 8, 3, 5, 3, 6,
    5, 2, 6, 2, 1, 8, 2, 1, 2, 1, 6, 2, 0, 9,
)


@dataclass(frozen=True)
class NoteEvent:
    key: int
    start_time: float
    end_time: float
    velocity: int = 80
    tip_idx: int = -1


def robopianist_part_to_tip_idx(part: int) -> int:
    if 0 <= part <= 4:
        return part + 5
    if 5 <= part <= 9:
        return part - 5
    return -1


class SongArrays(NamedTuple):
    """Device-resident JAX pytree of 50 Hz score tensors (passed inside XLA consts)."""

    due_keys: jnp.ndarray  # [T + pad, 88] float32
    held_keys: jnp.ndarray  # [T + pad, 88] float32
    note_onset: jnp.ndarray  # [T + pad, 88] bool
    tip_active: jnp.ndarray  # [T + pad, 10] float32
    tip_target_pos: jnp.ndarray  # [T + pad, 10, 3] float32
    goal_table: jnp.ndarray  # [T + 1, 1376] float32 = concat(key_lookahead[1056], tip_lookahead[320])
    num_steps: int  # static (stored as Python int outside pytree or handled via wrapper)


def _build_song_arrays(
    name: str,
    notes: list[NoteEvent],
    total_time: float,
    key_press_pos: np.ndarray,
) -> tuple[dict[str, jnp.ndarray], dict[str, Any]]:
    """Discretize note events at 50 Hz and precompute dense `goal_table [T+1, 1376]`."""
    # Trim leading silence (matches _trim_silence in virtuoso_sharpa/music/song.py)
    t0 = min(n.start_time for n in notes)
    notes = [
        NoteEvent(
            key=n.key,
            start_time=max(0.0, n.start_time - t0),
            end_time=max(DT_CTRL, n.end_time - t0),
            velocity=n.velocity,
            tip_idx=n.tip_idx,
        )
        for n in notes
    ]
    max_note_end = max(n.end_time for n in notes)
    duration_sec = float(max(total_time - t0, max_note_end))
    num_steps = max(1, int(math.ceil(duration_sec / DT_CTRL)))

    pad_steps = KEY_LOOKAHEAD_STEPS + 1
    total_rows = num_steps + pad_steps

    due_keys = np.zeros((total_rows, NUM_KEYS), dtype=np.float32)
    held_keys = np.zeros((total_rows, NUM_KEYS), dtype=np.float32)
    note_onset = np.zeros((total_rows, NUM_KEYS), dtype=np.bool_)
    fingertip_key_idx = np.full((total_rows, NUM_FINGERTIPS), -1, dtype=np.int64)

    chronological = sorted(notes, key=lambda n: (n.start_time, n.key))
    onset_steps_by_key: list[tuple[int, int]] = []
    for note in chronological:
        if not (0 <= note.key < NUM_KEYS):
            continue
        s0 = max(0, min(num_steps - 1, int(round(note.start_time / DT_CTRL))))
        s1 = max(s0 + 1, min(num_steps, int(round(note.end_time / DT_CTRL))))
        due_keys[s0:s1, note.key] = 1.0
        note_onset[s0, note.key] = True
        onset_steps_by_key.append((s0, note.key))
        if s1 > s0 + 1:
            held_keys[s0 + 1 : s1, note.key] = 1.0
        if 0 <= note.tip_idx < NUM_FINGERTIPS:
            fingertip_key_idx[s0:s1, note.tip_idx] = note.key

    for s0, key in onset_steps_by_key:
        held_keys[s0, key] = 0.0

    tip_active = (fingertip_key_idx >= 0).astype(np.float32)
    safe_idx = np.clip(fingertip_key_idx, 0, NUM_KEYS - 1)
    tip_target_pos = key_press_pos[safe_idx] * tip_active[..., None]  # [total_rows, 10, 3]
    tip_features = np.concatenate([tip_active[..., None], tip_target_pos], axis=-1)  # [total_rows, 10, 4]

    # Precompute dense goal_table[t] = concat(key_lookahead[1056], tip_lookahead[320]) for t in 0..num_steps
    key_offsets = np.arange(KEY_LOOKAHEAD_FRAMES, dtype=np.int64) * KEY_LOOKAHEAD_STRIDE
    tip_offsets = np.arange(TIP_LOOKAHEAD_FRAMES, dtype=np.int64) * TIP_LOOKAHEAD_STRIDE
    steps_all = np.arange(num_steps + 1, dtype=np.int64)
    key_lh = due_keys[steps_all[:, None] + key_offsets[None, :]].reshape(num_steps + 1, -1)  # [T+1, 1056]
    tip_lh = tip_features[steps_all[:, None] + tip_offsets[None, :]].reshape(num_steps + 1, -1)  # [T+1, 320]
    goal_table = np.concatenate([key_lh, tip_lh], axis=-1).astype(np.float32)  # [T+1, 1376]

    song_jax = {
        "due_keys": jnp.asarray(due_keys, dtype=jnp.float32),
        "held_keys": jnp.asarray(held_keys, dtype=jnp.float32),
        "note_onset": jnp.asarray(note_onset, dtype=jnp.bool_),
        "tip_active": jnp.asarray(tip_active, dtype=jnp.float32),
        "tip_target_pos": jnp.asarray(tip_target_pos, dtype=jnp.float32),
        "goal_table": jnp.asarray(goal_table, dtype=jnp.float32),
    }

    keys_used = sorted({n.key for n in notes})
    lh_keys = sorted({n.key for n in notes if 0 <= n.tip_idx <= 4})
    rh_keys = sorted({n.key for n in notes if 5 <= n.tip_idx <= 9})
    summary = {
        "name": name,
        "num_steps": num_steps,
        "duration_sec": round(duration_sec, 3),
        "num_notes": len(notes),
        "left_hand_notes": sum(1 for n in notes if 0 <= n.tip_idx <= 4),
        "right_hand_notes": sum(1 for n in notes if 5 <= n.tip_idx <= 9),
        "unique_keys": len(keys_used),
        "keys_used": keys_used,
        "lh_keys": lh_keys,
        "rh_keys": rh_keys,
        "min_key": keys_used[0],
        "max_key": keys_used[-1],
        "active_frames": int(due_keys[:num_steps].any(axis=-1).sum()),
        "due_keys_np": due_keys[:num_steps].copy(),
    }
    return song_jax, summary


def load_twinkle_twinkle_jax(
    metadata_path: str | Path = "assets/scene_metadata.json",
    midi_path: str | Path = "assets/songs/twinkle-twinkle-trimmed.mid",
) -> tuple[dict[str, jnp.ndarray], dict[str, Any]]:
    """Load TwinkleTwinkleRousseau into JAX arrays matching `virtuoso_sharpa/music/song.py` bit-for-bit."""
    import pretty_midi

    meta = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
    key_press_pos = np.asarray(meta["key_press_pos"], dtype=np.float32)
    assert key_press_pos.shape == (NUM_KEYS, 3)

    pm = pretty_midi.PrettyMIDI(str(midi_path))
    raw_notes = []
    for inst in pm.instruments:
        raw_notes.extend(inst.notes)
    sorted_notes = sorted(raw_notes, key=lambda n: n.start)
    assert len(sorted_notes) == len(ROBOPIANIST_TWINKLE_ROUSSEAU_FINGERING), (
        f"Expected 34 notes in {midi_path}, got {len(sorted_notes)}"
    )

    notes: list[NoteEvent] = []
    for i, n in enumerate(sorted_notes):
        if MIDI_A0 <= n.pitch <= MIDI_C8:
            part = ROBOPIANIST_TWINKLE_ROUSSEAU_FINGERING[i]
            notes.append(
                NoteEvent(
                    key=int(n.pitch) - MIDI_A0,
                    start_time=float(n.start),
                    end_time=float(max(n.end, n.start + DT_CTRL)),
                    velocity=max(1, min(127, int(n.velocity))),
                    tip_idx=robopianist_part_to_tip_idx(part),
                )
            )
    total_time = max((n.end_time for n in notes), default=0.0)
    return _build_song_arrays("TwinkleTwinkleRousseau", notes, total_time, key_press_pos)


def load_rondo_alla_turca_jax(
    metadata_path: str | Path = "assets/scene_metadata.json",
    json_path: str | Path = "assets/songs/rondo_alla_turca_fingerings.json",
) -> tuple[dict[str, jnp.ndarray], dict[str, Any]]:
    """Load Mozart's Rondo Alla Turca (1600 steps @ 50 Hz = 32s, 370 notes, 28 keys A2..C6)."""
    meta = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
    key_press_pos = np.asarray(meta["key_press_pos"], dtype=np.float32)
    assert key_press_pos.shape == (NUM_KEYS, 3)

    data = json.loads(Path(json_path).read_text(encoding="utf-8"))
    notes = [
        NoteEvent(
            key=int(n["key"]),
            start_time=float(n["start_time"]),
            end_time=float(max(float(n["end_time"]), float(n["start_time"]) + DT_CTRL)),
            velocity=int(n.get("velocity", 80)),
            tip_idx=int(n.get("tip_idx", -1)),
        )
        for n in data["notes"]
    ]
    total_time = float(data.get("total_time", max((n.end_time for n in notes), default=0.0)))
    return _build_song_arrays("RondoAllaTurca", notes, total_time, key_press_pos)


def load_song_jax(
    name: str,
    metadata_path: str | Path = "assets/scene_metadata.json",
) -> tuple[dict[str, jnp.ndarray], dict[str, Any]]:
    """Dispatch song loader by canonical name (`twinkle_twinkle` | `rondo_alla_turca`)."""
    norm = name.strip().lower().replace("-", "_").replace(" ", "_")
    if norm in ("twinkle_twinkle", "twinkle", "twinkletwinklerousseau", "twinkle_twinkle_rousseau"):
        return load_twinkle_twinkle_jax(metadata_path=metadata_path)
    if norm in (
        "rondo_alla_turca",
        "ronda_alla_turca",
        "rondoallaturca",
        "rondo",
        "turca",
        "alla_turca",
        "turkish_march",
        "k331",
    ):
        return load_rondo_alla_turca_jax(metadata_path=metadata_path)
    raise ValueError(f"Unknown song {name!r}; expected 'twinkle_twinkle' or 'rondo_alla_turca'")


def _compute_onset_f1_np(pred: np.ndarray, target: np.ndarray, tolerance_steps: int = 2) -> tuple[float, float, float]:
    """Exact match to `virtuoso_sharpa.music.song._compute_onset_f1`."""
    if pred.shape[0] == 0:
        return 0.0, 0.0, 0.0
    pred_on = np.zeros_like(pred, dtype=bool)
    pred_on[0] = pred[0]
    if pred.shape[0] > 1:
        pred_on[1:] = pred[1:] & (~pred[:-1])

    tgt_on = np.zeros_like(target, dtype=bool)
    tgt_on[0] = target[0]
    if target.shape[0] > 1:
        tgt_on[1:] = target[1:] & (~target[:-1])

    total_pred = int(pred_on.sum())
    total_tgt = int(tgt_on.sum())
    if total_pred == 0 or total_tgt == 0:
        return 0.0, 0.0, 0.0

    matched = 0
    for key in range(pred_on.shape[1]):
        p_times = np.flatnonzero(pred_on[:, key]).tolist()
        t_times = np.flatnonzero(tgt_on[:, key]).tolist()
        if not p_times or not t_times:
            continue
        used_p: set[int] = set()
        for t_step in t_times:
            best_idx = -1
            best_dist = tolerance_steps + 1
            for i, p_step in enumerate(p_times):
                if i in used_p:
                    continue
                d = abs(p_step - t_step)
                if d <= tolerance_steps and d < best_dist:
                    best_dist = d
                    best_idx = i
            if best_idx >= 0:
                used_p.add(best_idx)
                matched += 1

    prec = matched / total_pred
    rec = matched / total_tgt
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
    return float(prec), float(rec), float(f1)


def compute_note_f1(
    p_key_traj: np.ndarray,
    due_keys: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Exact apples-to-apples Note F1 + per-key recall matching `virtuoso_sharpa.music.song.compute_note_f1`."""
    p = np.asarray(p_key_traj, dtype=np.float32)
    d = np.asarray(due_keys, dtype=np.float32)
    t_len = min(p.shape[0], d.shape[0])
    p = p[:t_len]
    d = d[:t_len]

    pred = p > threshold
    target = d > 0.5
    tp = float((pred & target).sum())
    fp = float((pred & (~target)).sum())
    fn = float(((~pred) & target).sum())

    precision = tp / (tp + fp) if (tp + fp) > 0.0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0.0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0.0 else 0.0
    on_p, on_r, on_f1 = _compute_onset_f1_np(pred, target)

    # Per-key recall breakdown for diagnostic visibility
    per_key_recall: dict[int, float] = {}
    for k in range(NUM_KEYS):
        due_cnt = int(target[:, k].sum())
        if due_cnt > 0:
            per_key_recall[k] = round(float((pred[:, k] & target[:, k]).sum()) / due_cnt, 4)

    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "active_frames": float(target.any(axis=-1).sum()),
        "onset_precision": float(on_p),
        "onset_recall": float(on_r),
        "onset_f1": float(on_f1),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "per_key_recall": per_key_recall,
    }
