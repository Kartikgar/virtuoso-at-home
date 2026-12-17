"""Headless HD recital renderer and polyphonic grand-piano audio synthesizer.

Rolls out a trained Virtuoso policy deterministically over ``TwinkleTwinkleRousseau``
in MuJoCo / MuJoCo Warp, renders 1280x720 50 FPS Virtuoso-grade video via headless
EGL ``mujoco.Renderer`` (visual meshes only — collision primitives hidden, 4x MSAA,
hero three-quarter camera + optional top-down picture-in-picture inset + minimal
glass HUD + warm gold/coral real-time key-depression highlighting), synthesizes
polyphonic harmonic grand-piano audio directly from simulated key depressions and
sustain pedal events, exports keyframe PNGs + a 2x3 contact sheet, and muxes
video + AAC audio into an H.264 MP4 via ``ffmpeg``.
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import Any

# Configure headless EGL before importing mujoco
os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import torch

from virtuoso_sharpa.music.song import AVAILABLE_SONGS, SongData, compute_note_f1, load_song
from virtuoso_sharpa.spec import (
    ACTION_DIM,
    ACT_FINGERS,
    ACT_LEFT_FINGERS,
    ACT_RIGHT_FINGERS,
    ACT_WRISTS,
    CONTROL_HZ,
    DT_CTRL,
    FINGERTIP_SITE_NAMES,
    NUM_KEYS,
    NUM_ROBOT_JOINTS,
    QPOS_KEYS,
    QPOS_LEFT_ARM,
    QPOS_RIGHT_ARM,
    QPOS_ROBOT,
    VirtuosoConfig,
    pack_obs,
    pack_state,
    unpack_state,
)

MIDI_A0 = 21
_NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


def key_to_note_name(key_idx: int) -> str:
    """Convert piano key index `0..87` (A0..C8) to musical note name (e.g. `C4`)."""
    midi = MIDI_A0 + int(key_idx)
    octave = midi // 12 - 1
    return f"{_NOTE_NAMES[midi % 12]}{octave}"


# ---------------------------------------------------------------------------
# Polyphonic Additive-Harmonic Grand Piano Synthesizer (zero external SoundFont)
# ---------------------------------------------------------------------------

def _extract_simulated_note_events(
    p_key_traj: np.ndarray,
    v_key_traj: np.ndarray | None = None,
    sustain_traj: np.ndarray | None = None,
    fps: int = CONTROL_HZ,
    press_threshold: float = 0.5,
    release_threshold: float = 0.35,
) -> list[tuple[int, float, float, float]]:
    """Detect `(key_idx, onset_sec, release_sec, gain)` from simulated key trajectories.

    Uses mild hysteresis (`press_threshold=0.5`, `release_threshold=0.35`) to prevent
    spurious micro-chatter around 0.5, and honors the sustain pedal (`sustain > 0.5`)
    so damped strings continue ringing until the pedal lifts.
    """
    t_steps, n_keys = p_key_traj.shape
    dt = 1.0 / float(fps)
    sustain = (
        (sustain_traj > 0.5)
        if sustain_traj is not None and len(sustain_traj) >= t_steps
        else np.zeros((t_steps,), dtype=bool)
    )

    events: list[tuple[int, float, float, float]] = []

    for k in range(n_keys):
        p = p_key_traj[:, k]
        key_down = False
        sounding = False
        onset_t = 0
        onset_gain = 0.7

        for t in range(t_steps):
            val = float(p[t])
            sus = bool(sustain[t])

            if not key_down and val > press_threshold:
                if sounding:
                    events.append((k, onset_t * dt, max((onset_t + 1) * dt, t * dt), onset_gain))
                key_down = True
                sounding = True
                onset_t = t

                if v_key_traj is not None:
                    v_lo = max(0, t - 1)
                    v_hi = min(t_steps, t + 2)
                    peak_v = float(np.max(np.maximum(v_key_traj[v_lo:v_hi, k], 0.0)))
                    onset_gain = float(np.clip(0.45 + 0.08 * peak_v, 0.45, 1.0))
                else:
                    onset_gain = 0.78

            elif key_down and val <= release_threshold:
                key_down = False
                if sounding and not sus:
                    events.append((k, onset_t * dt, max((onset_t + 1) * dt, t * dt), onset_gain))
                    sounding = False

            elif sounding and (not key_down) and (not sus):
                events.append((k, onset_t * dt, max((onset_t + 1) * dt, t * dt), onset_gain))
                sounding = False

        if sounding:
            events.append((k, onset_t * dt, t_steps * dt, onset_gain))

    return events


def _synthesize_piano_note(
    key_idx: int,
    hold_sec: float,
    gain: float,
    sample_rate: int = 44100,
) -> np.ndarray:
    """Synthesize one realistic acoustic grand-piano note (mono float32)."""
    midi_note = MIDI_A0 + key_idx
    f0 = 440.0 * (2.0 ** ((midi_note - 69.0) / 12.0))

    release_sec = 0.16
    total_sec = max(0.06, hold_sec) + release_sec
    n_samples = int(math.ceil(total_sec * sample_rate))
    t = np.arange(n_samples, dtype=np.float64) / float(sample_rate)

    b_inharm = float(np.clip(0.00012 * (2.0 ** ((key_idx - 39.0) / 18.0)), 2e-5, 0.006))
    base_decay = 0.55 + 1.85 * (key_idx / 87.0) ** 1.35
    brightness = 0.65 + 0.55 * gain

    sig = np.zeros(n_samples, dtype=np.float64)
    nyquist_limit = 0.45 * sample_rate
    num_harmonics = 9

    for h in range(1, num_harmonics + 1):
        fh = h * f0 * math.sqrt(1.0 + b_inharm * h * h)
        if fh >= nyquist_limit:
            break

        amp = (1.0 / (h ** (1.35 / brightness))) * (1.0 if h != 7 else 0.45)
        decay_fast = base_decay * (1.0 + 0.85 * (h - 1) ** 1.25)
        decay_slow = base_decay * (0.35 + 0.30 * (h - 1))
        env = 0.65 * np.exp(-decay_fast * t) + 0.35 * np.exp(-decay_slow * t)

        phase = 2.0 * math.pi * fh * t
        if h <= 3:
            detune = 2.0 ** (0.35 / 1200.0)
            partial = 0.55 * np.sin(phase) + 0.45 * np.sin(phase * detune + 0.17 * h)
        else:
            partial = np.sin(phase + 0.11 * h)

        sig += amp * env * partial

    hammer_env = np.exp(-t / 0.006) * (1.0 - np.exp(-t / 0.0008))
    sig += 0.10 * gain * hammer_env * np.sin(2.0 * math.pi * min(f0 * 2.5, 2200.0) * t)

    attack_samples = max(1, int(0.004 * sample_rate))
    if attack_samples < n_samples:
        attack = 0.5 * (1.0 - np.cos(np.pi * np.arange(attack_samples) / attack_samples))
        sig[:attack_samples] *= attack

    rel_start = min(n_samples, int(round(hold_sec * sample_rate)))
    if rel_start < n_samples:
        rel_t = (np.arange(n_samples - rel_start, dtype=np.float64)) / float(sample_rate)
        damper = np.exp(-rel_t / 0.045) * np.linspace(1.0, 0.0, n_samples - rel_start)
        sig[rel_start:] *= damper

    eq = 0.85 + 0.30 * math.exp(-((key_idx - 48.0) / 28.0) ** 2)
    return (sig * (0.28 * gain * eq)).astype(np.float32)


def _apply_concert_reverb(stereo: np.ndarray, sample_rate: int = 44100) -> np.ndarray:
    """Apply subtle, fast concert-hall stereo reverb using FFT convolution."""
    try:
        from scipy.signal import fftconvolve
    except ImportError:
        return stereo

    ir_sec = 0.38
    ir_len = int(ir_sec * sample_rate)
    t = np.arange(ir_len, dtype=np.float64) / float(sample_rate)
    rng = np.random.default_rng(12345)

    out = np.empty_like(stereo)
    for ch in range(2):
        ir = np.zeros(ir_len, dtype=np.float64)
        ir[0] = 1.0
        for delay_ms, amp in ((11, 0.14), (23, 0.10), (37, 0.07), (53, 0.05)):
            idx = int((delay_ms + ch * 2.5) * sample_rate / 1000.0)
            if idx < ir_len:
                ir[idx] += amp
        noise = rng.standard_normal(ir_len)
        tail = 0.028 * noise * np.exp(-t / 0.11) * (1.0 - np.exp(-t / 0.012))
        ir += tail
        conv = fftconvolve(stereo[:, ch], ir, mode="full")[: stereo.shape[0]]
        out[:, ch] = conv.astype(np.float32)
    return out


def synthesize_piano_audio(
    p_key_traj: np.ndarray | torch.Tensor,
    v_key_traj: np.ndarray | torch.Tensor | None = None,
    sustain_traj: np.ndarray | torch.Tensor | None = None,
    fps: int = CONTROL_HZ,
    sample_rate: int = 44100,
    press_threshold: float = 0.5,
) -> tuple[np.ndarray, int]:
    """Synthesize stereo 44.1 kHz grand-piano audio from simulated key trajectories."""
    p_np = p_key_traj.detach().cpu().numpy() if isinstance(p_key_traj, torch.Tensor) else np.asarray(p_key_traj)
    v_np = (
        v_key_traj.detach().cpu().numpy()
        if isinstance(v_key_traj, torch.Tensor)
        else (np.asarray(v_key_traj) if v_key_traj is not None else None)
    )
    s_np = (
        sustain_traj.detach().cpu().numpy()
        if isinstance(sustain_traj, torch.Tensor)
        else (np.asarray(sustain_traj) if sustain_traj is not None else None)
    )

    t_steps = p_np.shape[0]
    duration_sec = t_steps / float(fps)
    total_samples = max(1, int(round(duration_sec * sample_rate)))
    mix = np.zeros((total_samples, 2), dtype=np.float32)

    events = _extract_simulated_note_events(
        p_key_traj=p_np,
        v_key_traj=v_np,
        sustain_traj=s_np,
        fps=fps,
        press_threshold=press_threshold,
    )

    for key_idx, onset_sec, release_sec, gain in events:
        start_sample = int(round(onset_sec * sample_rate))
        if start_sample >= total_samples:
            continue
        hold_sec = max(0.03, release_sec - onset_sec)
        mono = _synthesize_piano_note(key_idx, hold_sec=hold_sec, gain=gain, sample_rate=sample_rate)

        end_sample = min(total_samples, start_sample + mono.shape[0])
        seg = mono[: end_sample - start_sample]

        pan = -0.35 + 0.70 * (key_idx / 87.0)
        left_g = math.cos((pan + 1.0) * math.pi / 4.0)
        right_g = math.sin((pan + 1.0) * math.pi / 4.0)

        mix[start_sample:end_sample, 0] += seg * left_g
        mix[start_sample:end_sample, 1] += seg * right_g

    if events:
        mix = _apply_concert_reverb(mix, sample_rate=sample_rate)
        peak = float(np.max(np.abs(mix)))
        if peak > 0.85:
            mix = np.tanh(mix / max(peak, 1.0) * 1.15) * 0.92
        mix = np.clip(mix, -0.98, 0.98)

    return mix, len(events)


def write_wav(path: str | Path, stereo_audio: np.ndarray, sample_rate: int = 44100) -> Path:
    """Write float32 stereo audio in ``[-1, 1]`` to a 16-bit PCM WAV file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(stereo_audio * 32767.0, -32767.0, 32767.0).astype("<i2")
    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm.tobytes())
    return out_path


# ---------------------------------------------------------------------------
# MuJoCo Visual Scene Options, Key Highlighting, Camera & HUD Compositor
# ---------------------------------------------------------------------------

def _make_visual_scene_option() -> Any:
    """Create `MjvOption` showing visual STL meshes (groups 0-2) and hiding collision geoms (group 3) & sites."""
    import mujoco

    vopt = mujoco.MjvOption()
    mujoco.mjv_defaultOption(vopt)
    vopt.geomgroup[:] = [1, 1, 1, 0, 0, 0]
    vopt.sitegroup[:] = [0, 0, 0, 0, 0, 0]
    return vopt


def _find_piano_key_geom_ids(mj_model: Any) -> list[list[int]]:
    """Map each piano key index `0..87` to the MuJoCo geom IDs belonging to that key body."""
    import mujoco

    key_geoms: list[list[int]] = [[] for _ in range(NUM_KEYS)]
    n_jnt = min(NUM_KEYS, int(mj_model.njnt))
    body_to_key: dict[int, int] = {}
    for j in range(n_jnt):
        qadr = int(mj_model.jnt_qposadr[j])
        if 0 <= qadr < NUM_KEYS:
            body_to_key[int(mj_model.jnt_bodyid[j])] = qadr

    for gid in range(int(mj_model.ngeom)):
        bid = int(mj_model.geom_bodyid[gid])
        if bid in body_to_key:
            key_geoms[body_to_key[bid]].append(gid)

    if not any(key_geoms):
        for gid in range(int(mj_model.ngeom)):
            name = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            for prefix in ("key_", "white_key_", "black_key_"):
                if prefix in name:
                    tail = name.split(prefix, 1)[1].split("_")[0]
                    if tail.isdigit():
                        idx = int(tail)
                        if 0 <= idx < NUM_KEYS:
                            key_geoms[idx].append(gid)
    return key_geoms


def _configure_hero_camera(mj_model: Any, camera_name: str | None = None) -> Any:
    """Return a named scene camera (preferring `hero_cam`) or a tuned Virtuoso free MjvCamera."""
    import mujoco

    if camera_name:
        cid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
        if cid >= 0:
            return camera_name

    for candidate in ("hero_cam", "hero", "piano_hero", "recital", "front_cam", "overview"):
        cid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_CAMERA, candidate)
        if cid >= 0:
            return candidate

    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = np.array([0.08, 0.0, 0.16], dtype=np.float64)
    cam.distance = 1.18
    cam.elevation = -34.0
    cam.azimuth = 152.0
    return cam


def _load_key_press_pos(xml_path: Path, metadata_path: Path | None = None) -> torch.Tensor:
    """Load `key_press_pos [88, 3]` from scene metadata JSON or infer from MuJoCo XML."""
    candidates: list[Path] = []
    if metadata_path is not None:
        candidates.append(metadata_path)
    candidates.append(xml_path.parent / "scene_metadata.json")
    candidates.append(Path("assets/scene_metadata.json"))

    for cand in candidates:
        if cand.is_file():
            meta = json.loads(cand.read_text(encoding="utf-8"))
            if "key_press_pos" in meta:
                return torch.tensor(meta["key_press_pos"], dtype=torch.float32)

    import mujoco

    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    pos = np.zeros((NUM_KEYS, 3), dtype=np.float32)
    for j in range(min(NUM_KEYS, int(model.njnt))):
        bid = int(model.jnt_bodyid[j])
        pos[j] = data.xpos[bid]
    return torch.from_numpy(pos)


def _load_font(size: int, bold: bool = False, mono: bool = False) -> Any:
    """Load a crisp TrueType font with graceful fallback."""
    from PIL import ImageFont

    if mono:
        candidates = (
            "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf"
            if bold
            else "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
        )
    elif bold:
        candidates = (
            "/usr/share/fonts/truetype/clear-sans/ClearSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        )
    else:
        candidates = (
            "/usr/share/fonts/truetype/clear-sans/ClearSans-Medium.ttf",
            "/usr/share/fonts/truetype/clear-sans/ClearSans-Regular.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        )
    for fp in candidates:
        if Path(fp).is_file():
            try:
                return ImageFont.truetype(fp, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


class _HudCompositor:
    """Clean, minimal Virtuoso-style HUD + optional Picture-in-Picture overhead compositor."""

    def __init__(
        self,
        width: int,
        height: int,
        total_sec: float,
        metrics: dict[str, float],
        song_title: str = "TwinkleTwinkleRousseau",
        enable_hud: bool = True,
        enable_pip: bool = True,
    ) -> None:
        self.width = int(width)
        self.height = int(height)
        self.total_sec = max(0.01, float(total_sec))
        self.metrics = metrics
        self.song_title = song_title
        self.enable_hud = bool(enable_hud)
        self.enable_pip = bool(enable_pip)

        if self.enable_hud or self.enable_pip:
            self.font_title = _load_font(19, bold=True)
            self.font_sub = _load_font(14, bold=False)
            self.font_mono = _load_font(15, bold=True, mono=True)
            self.font_small = _load_font(12, bold=True)

    def compose(
        self,
        frame_rgb: np.ndarray,
        t_idx: int,
        fps: int,
        p_t: np.ndarray,
        due_t: np.ndarray,
        sustain_on: bool,
        pip_rgb: np.ndarray | None = None,
    ) -> np.ndarray:
        if not self.enable_hud and (not self.enable_pip or pip_rgb is None):
            return frame_rgb

        from PIL import Image, ImageDraw

        base = Image.fromarray(frame_rgb, mode="RGB").convert("RGBA")
        overlay = Image.new("RGBA", (self.width, self.height), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)

        # 1. Top-left dark translucent glass badge (title + live time + real-sim F1)
        if self.enable_hud:
            pad = 16
            box_w = min(510, self.width - 32)
            box_h = 68
            draw.rounded_rectangle(
                (pad, pad, pad + box_w, pad + box_h),
                radius=10,
                fill=(12, 16, 24, 185),
                outline=(255, 255, 255, 38),
                width=1,
            )
            draw.text(
                (pad + 14, pad + 9),
                f"VIRTUOSO-SHARPA  ·  {self.song_title}",
                fill=(248, 250, 252, 245),
                font=self.font_title,
            )
            cur_sec = t_idx / float(fps)
            f1 = self.metrics.get("f1", 0.0)
            prec = self.metrics.get("precision", 0.0)
            rec = self.metrics.get("recall", 0.0)
            draw.text(
                (pad + 14, pad + 38),
                f"t = {cur_sec:4.2f} / {self.total_sec:4.2f} s   |   Real-Sim F1 {f1:.3f}  (P {prec:.3f} · R {rec:.3f})",
                fill=(252, 211, 77, 240),
                font=self.font_sub,
            )

        # 2. Top-right Picture-in-Picture Overhead Inset (active keyboard + hands)
        if self.enable_pip and pip_rgb is not None:
            pip_img = Image.fromarray(pip_rgb, mode="RGB")
            # Crop tightly around the keyboard + hands region of top_cam (vertical band)
            pw, ph = pip_img.size
            crop_box = (int(pw * 0.06), int(ph * 0.22), int(pw * 0.94), int(ph * 0.88))
            pip_crop = pip_img.crop(crop_box)
            target_w = min(390, int(self.width * 0.305))
            target_h = int(round(target_w * pip_crop.height / max(1, pip_crop.width)))
            pip_resized = pip_crop.resize((target_w, target_h), Image.Resampling.LANCZOS)

            px = self.width - target_w - 16
            py = 16
            draw.rounded_rectangle(
                (px - 3, py - 3, px + target_w + 3, py + target_h + 3),
                radius=9,
                fill=(12, 16, 24, 210),
                outline=(255, 255, 255, 65),
                width=1,
            )
            base = Image.alpha_composite(base, overlay)
            base.paste(pip_resized, (px, py))
            # Draw sleek PiP corner caption on fresh overlay
            overlay = Image.new("RGBA", (self.width, self.height), (0, 0, 0, 0))
            draw = ImageDraw.Draw(overlay)
            draw.rounded_rectangle(
                (px + 8, py + 7, px + 114, py + 25),
                radius=4,
                fill=(12, 16, 24, 185),
            )
            draw.text((px + 14, py + 9), "OVERHEAD VIEW", fill=(226, 232, 240, 235), font=self.font_small)

        # 3. Bottom translucent note & sustain pill + golden progress bar
        if self.enable_hud:
            pressed_keys = [k for k in range(NUM_KEYS) if p_t[k] > 0.5]
            due_keys = [k for k in range(NUM_KEYS) if due_t[k] > 0.5]
            pressed_str = " ".join(key_to_note_name(k) for k in pressed_keys) if pressed_keys else "—"
            due_str = " ".join(key_to_note_name(k) for k in due_keys) if due_keys else "—"

            bar_h = 38
            bar_y = self.height - bar_h - 10
            draw.rounded_rectangle(
                (16, bar_y, self.width - 16, bar_y + bar_h),
                radius=8,
                fill=(12, 16, 24, 180),
                outline=(255, 255, 255, 32),
                width=1,
            )
            draw.text(
                (30, bar_y + 10),
                f"PRESSED: {pressed_str}",
                fill=(252, 211, 77, 245),
                font=self.font_mono,
            )
            draw.text(
                (340, bar_y + 10),
                f"SCORE: {due_str}",
                fill=(203, 213, 225, 230),
                font=self.font_mono,
            )
            # Sustain badge on right side
            sus_label = "SUSTAIN ON" if sustain_on else "SUSTAIN OFF"
            sus_fill = (217, 119, 6, 215) if sustain_on else (51, 65, 85, 165)
            sus_txt = (255, 251, 235, 245) if sustain_on else (148, 163, 184, 220)
            draw.rounded_rectangle(
                (self.width - 144, bar_y + 7, self.width - 28, bar_y + bar_h - 7),
                radius=5,
                fill=sus_fill,
            )
            draw.text((self.width - 132, bar_y + 11), sus_label, fill=sus_txt, font=self.font_small)

            # Progress bar along bottom edge
            prog = min(1.0, max(0.0, (t_idx + 1) / max(1.0, self.total_sec * fps)))
            draw.rectangle((0, self.height - 4, self.width, self.height), fill=(30, 41, 59, 200))
            draw.rectangle(
                (0, self.height - 4, int(round(self.width * prog)), self.height),
                fill=(250, 204, 21, 245),
            )

        out = Image.alpha_composite(base, overlay).convert("RGB")
        return np.asarray(out, dtype=np.uint8)


# ---------------------------------------------------------------------------
# Policy Loader & Deterministic Full-Song Rollout (MJWarp + Full-Parity CPU)
# ---------------------------------------------------------------------------

def _load_policy_checkpoint(
    checkpoint_path: str | Path | None,
    device: torch.device,
) -> tuple[Any | None, dict[str, Any]]:
    """Load trained `VirtuosoPolicy` from checkpoint (or return None for zero-action mode)."""
    if checkpoint_path is None:
        return None, {}

    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Policy checkpoint not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg_dict = ckpt.get("cfg", {}) if isinstance(ckpt, dict) else {}

    from virtuoso_sharpa.rl.policy import VirtuosoPolicy

    policy = VirtuosoPolicy(use_bf16=(device.type == "cuda")).to(device)
    if isinstance(ckpt, dict):
        state_dict = (
            ckpt.get("policy")
            or ckpt.get("policy_state_dict")
            or ckpt.get("model_state_dict")
            or ckpt
        )
    else:
        state_dict = ckpt

    policy.load_state_dict(state_dict)
    policy.eval()
    return policy, cfg_dict


@torch.no_grad()
def _rollout_cpu_mujoco(
    policy: Any | None,
    song: SongData,
    xml_path: Path,
    metadata_path: Path | None,
    cfg_dict: dict[str, Any],
    max_steps: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Full-parity deterministic CPU MuJoCo rollout (zero GPU VRAM allocated)."""
    import mujoco

    t_total = song.num_steps if max_steps is None else min(song.num_steps, int(max_steps))
    mj_model = mujoco.MjModel.from_xml_path(str(xml_path))
    mj_data = mujoco.MjData(mj_model)

    meta_p = metadata_path if (metadata_path is not None and metadata_path.is_file()) else (xml_path.parent / "scene_metadata.json")
    has_full_rig = meta_p.is_file() and mj_model.nq == 146 and mj_model.nu == NUM_ROBOT_JOINTS

    if not has_full_rig:
        home_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_KEY, "home")
        if home_id >= 0:
            mujoco.mj_resetDataKeyframe(mj_model, mj_data, home_id)
        mujoco.mj_forward(mj_model, mj_data)
        key_max_angle = np.maximum(mj_model.jnt_range[:NUM_KEYS, 1], 1e-4).astype(np.float32)
        n_substeps = max(1, int(round(DT_CTRL / float(mj_model.opt.timestep))))
        qpos_list, p_key_list, v_key_list = [], [], []
        for _ in range(t_total):
            for _ in range(n_substeps):
                mujoco.mj_step(mj_model, mj_data)
            qpos_list.append(mj_data.qpos.copy())
            p_key_list.append(np.clip(mj_data.qpos[:NUM_KEYS] / key_max_angle, 0.0, 1.0).astype(np.float32))
            v_key_list.append(mj_data.qvel[:NUM_KEYS].astype(np.float32))
        return np.stack(qpos_list), np.stack(p_key_list), np.stack(v_key_list)

    from virtuoso_sharpa.env.arm_ik import DualTianjiArmIK

    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    key_max_angle = torch.tensor(meta["key_max_angle"], dtype=torch.float32).clamp_min(1e-4)
    key_max_np = key_max_angle.numpy()
    q_home = np.array(meta["q_home"], dtype=np.float64)
    ctrl_home = np.array(meta["ctrl_home"], dtype=np.float64)
    finger_lim = torch.tensor(meta["finger_limits"], dtype=torch.float32)
    q_finger_home = torch.tensor(meta["q_finger_home"], dtype=torch.float32)
    finger_pos_span = (finger_lim[:, 1] - q_finger_home).clamp_min(1e-4)
    finger_neg_span = (q_finger_home - finger_lim[:, 0]).clamp_min(1e-4)

    tip_ids = [mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SITE, s) for s in FINGERTIP_SITE_NAMES]
    ik = DualTianjiArmIK(metadata_path=meta_p, device="cpu")

    cpu_policy = policy.to("cpu") if policy is not None else None
    if cpu_policy is not None and hasattr(cpu_policy, "use_bf16"):
        cpu_policy.use_bf16 = False
    cpu_song = song if song.device.type == "cpu" else load_song(song.name, song.key_press_pos.detach().cpu(), device="cpu")

    alpha = float(cfg_dict.get("action_ema", 0.5))
    wrist_pos_scale = tuple(cfg_dict.get("wrist_pos_scale", (0.14, 0.42, 0.14)))
    wrist_rot_scale = tuple(cfg_dict.get("wrist_rot_scale", (0.45, 0.45, 0.45)))
    substeps = int(cfg_dict.get("substeps", 5))

    mj_data.qpos[:] = q_home
    mj_data.qvel[:] = 0.0
    mj_data.ctrl[:] = ctrl_home
    mujoco.mj_forward(mj_model, mj_data)

    def _extract_state() -> torch.Tensor:
        q_rob = torch.from_numpy(mj_data.qpos[QPOS_ROBOT].astype(np.float32)).unsqueeze(0)
        dq_rob = torch.from_numpy(mj_data.qvel[QPOS_ROBOT].astype(np.float32)).unsqueeze(0)
        x_tip = torch.from_numpy(mj_data.site_xpos[tip_ids].astype(np.float32)).reshape(1, -1)
        p_key = (
            torch.from_numpy(mj_data.qpos[QPOS_KEYS].astype(np.float32)).unsqueeze(0) / key_max_angle.unsqueeze(0)
        ).clamp(0.0, 1.0)
        v_key = torch.from_numpy(mj_data.qvel[QPOS_KEYS].astype(np.float32)).unsqueeze(0)
        return pack_state(q_rob, dq_rob, x_tip, p_key, v_key)

    state = _extract_state()
    prev_action = torch.zeros((1, ACTION_DIM), dtype=torch.float32)

    qpos_traj = np.zeros((t_total, mj_model.nq), dtype=np.float64)
    p_key_traj = np.zeros((t_total, NUM_KEYS), dtype=np.float32)
    v_key_traj = np.zeros((t_total, NUM_KEYS), dtype=np.float32)

    for t in range(t_total):
        if cpu_policy is not None:
            fk, ft = cpu_song.get_lookahead(torch.tensor([t], dtype=torch.long))
            obs = pack_obs(state, prev_action, fk, ft)
            raw_action = cpu_policy(obs).clamp(-1.0, 1.0)
        else:
            raw_action = torch.zeros((1, ACTION_DIM), dtype=torch.float32)

        applied = (alpha * raw_action + (1.0 - alpha) * prev_action).clamp(-1.0, 1.0)

        a_f = applied[:, ACT_FINGERS]
        q_f_tgt = (
            q_finger_home.unsqueeze(0)
            + a_f.clamp_min(0.0) * finger_pos_span.unsqueeze(0)
            + a_f.clamp_max(0.0) * finger_neg_span.unsqueeze(0)
        )
        q_arm_cur = torch.from_numpy(
            np.concatenate([mj_data.qpos[QPOS_LEFT_ARM], mj_data.qpos[QPOS_RIGHT_ARM]]).astype(np.float32)
        ).unsqueeze(0)
        q_arm_tgt = ik.solve_delta_ik(
            q_arm_cur,
            applied[:, ACT_WRISTS],
            pos_scale=wrist_pos_scale,
            rot_scale=wrist_rot_scale,
            n_iters=2,
        )

        ctrl = np.empty((NUM_ROBOT_JOINTS,), dtype=np.float64)
        ctrl[0:7] = q_arm_tgt[0, 0:7].numpy()
        ctrl[7:29] = q_f_tgt[0, ACT_LEFT_FINGERS].numpy()
        ctrl[29:36] = q_arm_tgt[0, 7:14].numpy()
        ctrl[36:58] = q_f_tgt[0, ACT_RIGHT_FINGERS].numpy()
        mj_data.ctrl[:] = ctrl

        for _ in range(substeps):
            mujoco.mj_step(mj_model, mj_data)

        qpos_traj[t] = mj_data.qpos
        p_key_traj[t] = np.clip(mj_data.qpos[QPOS_KEYS] / key_max_np, 0.0, 1.0).astype(np.float32)
        v_key_traj[t] = mj_data.qvel[QPOS_KEYS].astype(np.float32)
        prev_action = applied
        state = _extract_state()

    return qpos_traj, p_key_traj, v_key_traj


@torch.no_grad()
def _rollout_deterministic(
    policy: Any | None,
    song: SongData,
    xml_path: Path,
    metadata_path: Path | None,
    device: torch.device,
    cfg_dict: dict[str, Any],
    max_steps: int | None = None,
    use_cpu_sim: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run deterministic full-song rollout and return `(qpos_traj, p_key_traj, v_key_traj)`."""
    t_total = song.num_steps if max_steps is None else min(song.num_steps, int(max_steps))
    action_ema = float(cfg_dict.get("action_ema", 0.5))

    if not use_cpu_sim and device.type == "cuda":
        try:
            from virtuoso_sharpa.env.mjwarp_env import VirtuosoMJWarpEnv

            cfg = VirtuosoConfig(
                num_envs=1,
                max_episode_steps=t_total + 16,
                action_ema=action_ema,
                noise_finger=0.0,
                noise_palm=0.0,
                wrist_pos_scale=tuple(cfg_dict.get("wrist_pos_scale", (0.14, 0.42, 0.14))),
                wrist_rot_scale=tuple(cfg_dict.get("wrist_rot_scale", (0.45, 0.45, 0.45))),
                substeps=int(cfg_dict.get("substeps", 5)),
                device=str(device),
                xml_path=str(xml_path),
                metadata_path=str(metadata_path) if metadata_path else str(xml_path.parent / "scene_metadata.json"),
            )

            init_params = set(inspect.signature(VirtuosoMJWarpEnv.__init__).parameters.keys())
            env_kwargs: dict[str, Any] = {}
            if "cfg" in init_params:
                env_kwargs["cfg"] = cfg
            if "config" in init_params:
                env_kwargs["config"] = cfg
            if "xml_path" in init_params:
                env_kwargs["xml_path"] = str(xml_path)
            if "metadata_path" in init_params:
                env_kwargs["metadata_path"] = cfg.metadata_path
            if "num_envs" in init_params:
                env_kwargs["num_envs"] = 1
            if "song" in init_params:
                env_kwargs["song"] = song
            if "device" in init_params:
                env_kwargs["device"] = str(device)
            if "deterministic" in init_params:
                env_kwargs["deterministic"] = True
            if "use_cuda_graph" in init_params:
                env_kwargs["use_cuda_graph"] = False

            env = VirtuosoMJWarpEnv(**env_kwargs)

            reset_params = set(inspect.signature(env.reset).parameters.keys())
            reset_kwargs: dict[str, Any] = {}
            if "env_ids" in reset_params:
                reset_kwargs["env_ids"] = torch.tensor([0], dtype=torch.long, device=device)
            if "song_start_steps" in reset_params:
                reset_kwargs["song_start_steps"] = torch.tensor([0], dtype=torch.long, device=device)
            elif "start_step" in reset_params:
                reset_kwargs["start_step"] = 0
            if "eval_mode" in reset_params:
                reset_kwargs["eval_mode"] = True
            if "deterministic" in reset_params:
                reset_kwargs["deterministic"] = True

            reset_out = env.reset(**reset_kwargs)
            if isinstance(reset_out, tuple):
                state = reset_out[0].to(device)
                obs = reset_out[1].to(device) if len(reset_out) > 1 and isinstance(reset_out[1], torch.Tensor) else None
            else:
                state = reset_out.to(device)
                obs = None

            step_params = set(inspect.signature(env.step).parameters.keys())
            step_kwargs: dict[str, Any] = {}
            if "add_noise" in step_params:
                step_kwargs["add_noise"] = False
            elif "deterministic" in step_params:
                step_kwargs["deterministic"] = True
            elif "explore" in step_params:
                step_kwargs["explore"] = False
            env_handles_ema = "apply_ema" in step_params or getattr(env, "applies_ema_internally", True)
            if "apply_ema" in step_params:
                step_kwargs["apply_ema"] = True
            if "auto_reset" in step_params:
                step_kwargs["auto_reset"] = False

            prev_action = torch.zeros((1, ACTION_DIM), dtype=torch.float32, device=device)
            qpos_list: list[np.ndarray] = []
            p_key_list: list[np.ndarray] = []
            v_key_list: list[np.ndarray] = []

            for t in range(t_total):
                if policy is not None:
                    if obs is None:
                        step_tensor = torch.tensor([t], dtype=torch.long, device=device)
                        fk, ft = song.get_lookahead(step_tensor)
                        obs_in = pack_obs(state, prev_action, fk, ft)
                    else:
                        obs_in = obs
                    raw_action = policy(obs_in).clamp(-1.0, 1.0)
                else:
                    raw_action = torch.zeros((1, ACTION_DIM), dtype=torch.float32, device=device)

                action_in = (
                    raw_action
                    if env_handles_ema
                    else (action_ema * raw_action + (1.0 - action_ema) * prev_action).clamp(-1.0, 1.0)
                )

                step_out = env.step(action_in, **step_kwargs)
                if isinstance(step_out, tuple):
                    next_state = step_out[0].to(device)
                    obs = step_out[1].to(device) if len(step_out) > 1 and isinstance(step_out[1], torch.Tensor) else None
                else:
                    next_state = step_out.to(device)
                    obs = None

                u = unpack_state(next_state)
                p_key_list.append(u.p_key[0].detach().cpu().numpy())
                v_key_list.append(u.v_key[0].detach().cpu().numpy())

                if hasattr(env, "get_qpos"):
                    qpos_np = env.get_qpos()[0].detach().cpu().numpy()
                elif hasattr(env, "qpos_torch"):
                    qpos_np = env.qpos_torch[0].detach().cpu().numpy()
                elif hasattr(env, "key_max_angle"):
                    k_max = env.key_max_angle.detach().cpu().numpy()
                    qpos_np = np.concatenate(
                        [u.p_key[0].detach().cpu().numpy() * k_max, u.q_robot[0].detach().cpu().numpy()],
                        axis=0,
                    )
                else:
                    qpos_np = np.concatenate(
                        [u.p_key[0].detach().cpu().numpy() * 0.08, u.q_robot[0].detach().cpu().numpy()],
                        axis=0,
                    )

                qpos_list.append(qpos_np.astype(np.float64))
                prev_action = action_ema * raw_action + (1.0 - action_ema) * prev_action
                state = next_state

            return (
                np.stack(qpos_list, axis=0),
                np.stack(p_key_list, axis=0),
                np.stack(v_key_list, axis=0),
            )
        except Exception as exc:
            print(f"[render_video] MJWarp rollout unavailable ({exc}); falling back to CPU MuJoCo.")

    return _rollout_cpu_mujoco(
        policy=policy,
        song=song,
        xml_path=xml_path,
        metadata_path=metadata_path,
        cfg_dict=cfg_dict,
        max_steps=max_steps,
    )


# ---------------------------------------------------------------------------
# Keyframe Selection & 2x3 Contact Sheet Builder
# ---------------------------------------------------------------------------

def _select_keyframe_indices(
    p_key_traj: np.ndarray,
    due_np: np.ndarray,
    num_keyframes: int = 6,
) -> list[int]:
    """Select `num_keyframes` musically active, evenly distributed frame indices across the song."""
    t_len = p_key_traj.shape[0]
    if t_len <= num_keyframes:
        return list(range(t_len))

    edges = np.linspace(0, t_len, num_keyframes + 1, dtype=int)
    chosen: list[int] = []
    for i in range(num_keyframes):
        lo = int(edges[i])
        hi = max(lo + 1, int(edges[i + 1]))
        # Prefer frames with the most correctly pressed keys (and high bimanual activity)
        correct = ((p_key_traj[lo:hi] > 0.5) & (due_np[lo:hi] > 0.5)).sum(axis=1)
        pressed = (p_key_traj[lo:hi] > 0.5).sum(axis=1)
        score = correct * 3.0 + pressed * 0.5
        best_rel = int(np.argmax(score))
        chosen.append(lo + best_rel)
    return chosen


def _build_contact_sheet(
    frame_paths: list[Path],
    output_path: Path,
    title: str,
    cols: int = 3,
    rows: int = 2,
    tile_w: int = 640,
    tile_h: int = 360,
) -> Path:
    """Assemble keyframe PNGs into a sleek titled 2x3 contact sheet."""
    from PIL import Image, ImageDraw

    header_h = 54
    pad = 12
    sheet_w = cols * tile_w + (cols + 1) * pad
    sheet_h = header_h + rows * tile_h + (rows + 1) * pad

    sheet = Image.new("RGB", (sheet_w, sheet_h), (14, 18, 26))
    draw = ImageDraw.Draw(sheet)
    font_hdr = _load_font(22, bold=True)
    draw.text((pad + 4, 14), title, fill=(248, 250, 252), font=font_hdr)

    for idx, fp in enumerate(frame_paths[: rows * cols]):
        r = idx // cols
        c = idx % cols
        x = pad + c * (tile_w + pad)
        y = header_h + pad + r * (tile_h + pad)
        tile = Image.open(fp).convert("RGB").resize((tile_w, tile_h), Image.Resampling.LANCZOS)
        sheet.paste(tile, (x, y))
        draw.rectangle((x, y, x + tile_w - 1, y + tile_h - 1), outline=(71, 85, 105), width=1)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_path)
    return output_path


# ---------------------------------------------------------------------------
# Main Public API: render_recital
# ---------------------------------------------------------------------------

def render_recital(
    checkpoint_path: str | Path | None,
    output_mp4: str | Path = "outputs/twinkle_recital.mp4",
    xml_path: str | Path = "assets/virtuoso_146dof.xml",
    device: str = "cpu",
    song_name: str = "twinkle_twinkle",
    width: int = 1280,
    height: int = 720,
    fps: int = CONTROL_HZ,
    sample_rate: int = 44100,
    camera_name: str | None = None,
    metadata_path: str | Path | None = None,
    max_steps: int | None = None,
    use_cpu_sim: bool = False,
    enable_hud: bool = True,
    enable_pip: bool = True,
    keyframes_dir: str | Path | None = None,
    contact_sheet_path: str | Path | None = None,
    num_keyframes: int = 6,
) -> dict[str, Any]:
    """Roll out a trained policy over ``song_name`` and render an HD MP4 with piano audio."""
    import mujoco
    from PIL import Image

    xml_p = Path(xml_path)
    if not xml_p.is_file():
        raise FileNotFoundError(f"MuJoCo XML not found: {xml_p}")

    meta_p = Path(metadata_path) if metadata_path is not None else (xml_p.parent / "scene_metadata.json")
    out_p = Path(output_mp4)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    torch_device = torch.device(device if (torch.cuda.is_available() or not device.startswith("cuda")) else "cpu")
    key_press_pos = _load_key_press_pos(xml_p, meta_p if meta_p.is_file() else None)
    policy, cfg_dict = _load_policy_checkpoint(checkpoint_path, torch_device)
    song = load_song(song_name, key_press_pos, device=torch_device)

    qpos_traj, p_key_traj, v_key_traj = _rollout_deterministic(
        policy=policy,
        song=song,
        xml_path=xml_p,
        metadata_path=meta_p if meta_p.is_file() else None,
        device=torch_device,
        cfg_dict=cfg_dict,
        max_steps=max_steps,
        use_cpu_sim=use_cpu_sim or (torch_device.type == "cpu"),
    )

    num_frames = int(qpos_traj.shape[0])
    due_np = song.due_keys[:num_frames].detach().cpu().numpy()
    sustain_np = song.sustain[:num_frames].detach().cpu().numpy()

    metrics = compute_note_f1(
        torch.from_numpy(p_key_traj),
        song.due_keys[:num_frames].detach().cpu(),
        threshold=0.5,
    )

    stereo_audio, num_note_events = synthesize_piano_audio(
        p_key_traj=p_key_traj,
        v_key_traj=v_key_traj,
        sustain_traj=sustain_np,
        fps=fps,
        sample_rate=sample_rate,
        press_threshold=0.5,
    )

    mj_model = mujoco.MjModel.from_xml_path(str(xml_p))
    mj_model.vis.global_.offwidth = max(int(mj_model.vis.global_.offwidth), int(width))
    mj_model.vis.global_.offheight = max(int(mj_model.vis.global_.offheight), int(height))
    mj_model.vis.quality.shadowsize = max(int(mj_model.vis.quality.shadowsize), 4096)
    mj_model.vis.quality.offsamples = max(int(mj_model.vis.quality.offsamples), 4)
    mj_data = mujoco.MjData(mj_model)

    vopt = _make_visual_scene_option()
    key_geoms = _find_piano_key_geom_ids(mj_model)
    orig_rgba = mj_model.geom_rgba.copy()
    gold_rgba = np.array([1.0, 0.78, 0.14, 1.0], dtype=np.float32)
    wrong_rgba = np.array([0.95, 0.34, 0.28, 1.0], dtype=np.float32)

    cam = _configure_hero_camera(mj_model, camera_name=camera_name)
    has_top_cam = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_CAMERA, "top_cam") >= 0
    use_pip = bool(enable_pip and has_top_cam and cam != "top_cam")

    compositor = _HudCompositor(
        width=width,
        height=height,
        total_sec=num_frames / float(fps),
        metrics=metrics,
        song_title=song.name,
        enable_hud=enable_hud,
        enable_pip=use_pip,
    )

    kf_indices: set[int] = set()
    kf_order: list[int] = []
    kf_dir_p: Path | None = None
    saved_keyframes: list[Path] = []
    if keyframes_dir is not None or contact_sheet_path is not None:
        kf_dir_p = Path(keyframes_dir) if keyframes_dir is not None else (out_p.parent / "render_frames")
        kf_dir_p.mkdir(parents=True, exist_ok=True)
        kf_order = _select_keyframe_indices(p_key_traj, due_np, num_keyframes=num_keyframes)
        kf_indices = set(kf_order)

    kf_frame_map: dict[int, Path] = {}

    with tempfile.TemporaryDirectory(prefix="virtuoso_recital_") as tmpdir:
        wav_path = write_wav(Path(tmpdir) / "piano_audio.wav", stereo_audio, sample_rate=sample_rate)

        ffmpeg_cmd = [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height}",
            "-r",
            str(fps),
            "-i",
            "-",
            "-i",
            str(wav_path),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "17",
            "-preset",
            "medium",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
            "-shortest",
            str(out_p),
        ]

        renderer = mujoco.Renderer(mj_model, height=height, width=width)
        pip_renderer = mujoco.Renderer(mj_model, height=360, width=640) if use_pip else None
        proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        assert proc.stdin is not None
        try:
            for t in range(num_frames):
                mj_data.qpos[:] = qpos_traj[t]
                mj_data.qvel[:] = 0.0
                mujoco.mj_forward(mj_model, mj_data)

                mj_model.geom_rgba[:] = orig_rgba
                p_t = p_key_traj[t]
                due_t = due_np[t]
                for k in range(NUM_KEYS):
                    if p_t[k] > 0.5 and key_geoms[k]:
                        color = gold_rgba if due_t[k] > 0.5 else wrong_rgba
                        for gid in key_geoms[k]:
                            mj_model.geom_rgba[gid] = color

                renderer.update_scene(mj_data, camera=cam, scene_option=vopt)
                frame_rgb = renderer.render()

                pip_rgb = None
                if pip_renderer is not None:
                    pip_renderer.update_scene(mj_data, camera="top_cam", scene_option=vopt)
                    pip_rgb = pip_renderer.render()

                final_rgb = compositor.compose(
                    frame_rgb=frame_rgb,
                    t_idx=t,
                    fps=fps,
                    p_t=p_t,
                    due_t=due_t,
                    sustain_on=bool(sustain_np[t] > 0.5),
                    pip_rgb=pip_rgb,
                )

                if t in kf_indices and kf_dir_p is not None:
                    slot = kf_order.index(t) + 1
                    fp = kf_dir_p / f"frame_{slot:02d}.png"
                    Image.fromarray(final_rgb).save(fp)
                    kf_frame_map[t] = fp

                proc.stdin.write(np.ascontiguousarray(final_rgb, dtype=np.uint8).tobytes())
        finally:
            renderer.close()
            if pip_renderer is not None:
                pip_renderer.close()
            proc.stdin.close()
            stderr_bytes = proc.stderr.read() if proc.stderr is not None else b""
            ret = proc.wait()
            if ret != 0:
                raise RuntimeError(f"ffmpeg failed (code {ret}): {stderr_bytes.decode('utf-8', errors='replace')}")

    saved_keyframes = [kf_frame_map[t] for t in kf_order if t in kf_frame_map]
    sheet_out: str | None = None
    if contact_sheet_path is not None and saved_keyframes:
        title = (
            f"Virtuoso-Sharpa (146-DoF Tianji + Sharpa Wave)  ·  {song.name}  ·  "
            f"Real-Sim Note F1 = {metrics['f1']:.4f} (P {metrics['precision']:.3f} / R {metrics['recall']:.3f})"
        )
        sheet_out = str(
            _build_contact_sheet(saved_keyframes, Path(contact_sheet_path), title=title)
        )

    return {
        "song": song.name,
        "checkpoint": str(checkpoint_path) if checkpoint_path is not None else None,
        "output_mp4": str(out_p),
        "f1": metrics["f1"],
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "onset_f1": metrics["onset_f1"],
        "active_frames": metrics["active_frames"],
        "num_frames": num_frames,
        "fps": fps,
        "duration_sec": num_frames / float(fps),
        "note_events_synthesized": num_note_events,
        "keyframe_paths": [str(p) for p in saved_keyframes],
        "contact_sheet": sheet_out,
    }


def _build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Render 1280x720 50 FPS Virtuoso-grade recital video with synthesized piano audio."
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to trained policy checkpoint (e.g. checkpoints/best.pt). Omit with --zero-policy for smoke test.",
    )
    parser.add_argument(
        "--zero-policy",
        action="store_true",
        help="Run with zero actions instead of loading a checkpoint (for rendering pipeline smoke test).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="outputs/twinkle_recital.mp4",
        help="Output MP4 path (default: outputs/twinkle_recital.mp4).",
    )
    parser.add_argument(
        "--xml",
        type=str,
        default="assets/virtuoso_146dof.xml",
        help="Path to MuJoCo XML scene (default: assets/virtuoso_146dof.xml).",
    )
    parser.add_argument(
        "--song",
        type=str,
        default="twinkle_twinkle",
        choices=list(AVAILABLE_SONGS),
        help=f"Song to evaluate and render (default: twinkle_twinkle; choices: {', '.join(AVAILABLE_SONGS)}).",
    )
    parser.add_argument("--metadata", type=str, default=None, help="Optional path to scene_metadata.json.")
    parser.add_argument("--device", type=str, default="cpu", help="Torch device (default: cpu).")
    parser.add_argument("--width", type=int, default=1280, help="Video width (default: 1280).")
    parser.add_argument("--height", type=int, default=720, help="Video height (default: 720).")
    parser.add_argument("--fps", type=int, default=CONTROL_HZ, help="Video FPS (default: 50).")
    parser.add_argument("--camera", type=str, default=None, help="Optional named MuJoCo camera.")
    parser.add_argument("--max-steps", type=int, default=None, help="Optional max rollout steps.")
    parser.add_argument("--cpu-sim", action="store_true", help="Force pure CPU MuJoCo rollout (zero GPU VRAM).")
    parser.add_argument("--no-hud", action="store_true", help="Disable glass HUD overlay.")
    parser.add_argument("--no-pip", action="store_true", help="Disable overhead Picture-in-Picture inset.")
    parser.add_argument("--keyframes-dir", type=str, default=None, help="Directory to export keyframe PNGs.")
    parser.add_argument("--contact-sheet", type=str, default=None, help="Path to export 2x3 contact sheet PNG.")
    parser.add_argument("--num-keyframes", type=int, default=6, help="Number of keyframe PNGs to export (default: 6).")
    return parser


def main() -> None:
    parser = _build_argparser()
    args = parser.parse_args()
    if args.checkpoint is None and not args.zero_policy:
        parser.error("Provide --checkpoint <path> or pass --zero-policy for a smoke-test render.")

    ckpt = None if args.zero_policy else args.checkpoint
    result = render_recital(
        checkpoint_path=ckpt,
        output_mp4=args.output,
        xml_path=args.xml,
        device=args.device,
        song_name=args.song,
        width=args.width,
        height=args.height,
        fps=args.fps,
        camera_name=args.camera,
        metadata_path=args.metadata,
        max_steps=args.max_steps,
        use_cpu_sim=args.cpu_sim,
        enable_hud=not args.no_hud,
        enable_pip=not args.no_pip,
        keyframes_dir=args.keyframes_dir,
        contact_sheet_path=args.contact_sheet,
        num_keyframes=args.num_keyframes,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
