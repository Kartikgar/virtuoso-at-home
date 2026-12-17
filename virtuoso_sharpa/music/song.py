"""GPU-resident 50 Hz music score loader and Note F1 metrics for Virtuoso-Sharpa.

Supports loading RoboPianist's ``TwinkleTwinkleRousseau`` piece with ground-truth
bimanual fingerings from:
1. Local cached protobuf/JSON in ``assets/songs/`` (parsed with a zero-dependency
   NoteSequence wire-format decoder so Python 3.12 compatibility is guaranteed).
2. Installed ``robopianist`` package (``robopianist.music.load``).
3. Remote download from ``google-research/robopianist`` (cached into ``assets/songs/``).
4. Built-in authentic bimanual ``TwinkleTwinkleRousseau`` score fallback.
"""

from __future__ import annotations

import itertools
import json
import math
import struct
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import torch

try:
    from virtuoso_sharpa.spec import (
        CONTROL_HZ,
        DT_CTRL,
        KEY_LOOKAHEAD_FRAMES,
        KEY_LOOKAHEAD_STEPS,
        KEY_LOOKAHEAD_STRIDE,
        NUM_FINGERTIPS,
        NUM_KEYS,
        TIP_LOOKAHEAD_FRAMES,
        TIP_LOOKAHEAD_STEPS,
        TIP_LOOKAHEAD_STRIDE,
    )
except ImportError:
    NUM_KEYS = 88
    NUM_FINGERTIPS = 10
    CONTROL_HZ = 50
    DT_CTRL = 0.02
    KEY_LOOKAHEAD_STEPS = 48
    KEY_LOOKAHEAD_STRIDE = 4
    KEY_LOOKAHEAD_FRAMES = 12
    TIP_LOOKAHEAD_STEPS = 16
    TIP_LOOKAHEAD_STRIDE = 2
    TIP_LOOKAHEAD_FRAMES = 8

MIDI_A0 = 21
MIDI_C8 = 108

# Candidate URLs in google-research/robopianist for TwinkleTwinkleRousseau.
ROBOPIANIST_TWINKLE_URLS: tuple[str, ...] = (
    "https://raw.githubusercontent.com/google-research/robopianist/main/"
    "robopianist/music/data/rousseau/twinkle-twinkle-little-star.proto",
    "https://raw.githubusercontent.com/google-research/robopianist/main/"
    "robopianist/music/data/twinkle_twinkle_rousseau.proto",
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SONGS_DIR = REPO_ROOT / "assets" / "songs"
CACHED_MIDI_NAME = "twinkle-twinkle-trimmed.mid"
CACHED_PROTO_NAME = "twinkle_twinkle_rousseau.proto"
CACHED_JSON_NAME = "twinkle_twinkle_rousseau.json"
RONDO_MIDI_NAME = "rondo_alla_turca.mid"
RONDO_FINGERING_JSON_NAME = "rondo_alla_turca_fingerings.json"

AVAILABLE_SONGS: tuple[str, ...] = ("twinkle_twinkle", "rondo_alla_turca")

# Exact ground-truth bimanual fingerings from robopianist/music/library.py
# (twinkle_twinkle_rousseau), in RoboPianist numbering (0..4=R thumb..pinky, 5..9=L thumb..pinky).
ROBOPIANIST_TWINKLE_ROUSSEAU_FINGERING: tuple[int, ...] = (
    1,  # C5
    9,  # C3
    5,  # C4
    0,  # C5
    3,  # G5
    6,  # E4
    3,  # G5
    8,  # C4
    4,  # A5
    5,  # F4
    4,  # A5
    8,  # C4
    3,  # G5
    6,  # E4
    4,  # G5
    8,  # C4
    3,  # F5
    5,  # D4
    3,  # F5
    6,  # B3
    5,  # C4
    2,  # E5
    6,  # A3
    2,  # E5
    1,  # D5
    8,  # F3
    2,  # E5
    1,  # D5
    2,  # E5
    1,  # D5
    6,  # G3
    2,  # E5
    0,  # C5
    9,  # C3
)


@dataclass(frozen=True)
class NoteEvent:
    """Single piano note event with optional bimanual finger assignment.

    Attributes:
        key: Piano key index in ``0..87`` (A0=0, C4=39, C8=87).
        start_time: Onset time in seconds (>= 0).
        end_time: Offset time in seconds (> start_time).
        velocity: MIDI velocity in ``1..127``.
        tip_idx: Fingertip index in Virtuoso-Sharpa convention:
            ``0..4`` = Left thumb..pinky, ``5..9`` = Right thumb..pinky,
            ``-1`` = unassigned.
    """

    key: int
    start_time: float
    end_time: float
    velocity: int = 80
    tip_idx: int = -1


@dataclass(frozen=True)
class ControlChangeEvent:
    """MIDI control change event (e.g., CC 64 sustain pedal)."""

    time: float
    control_number: int
    control_value: int


def robopianist_part_to_tip_idx(part: int) -> int:
    """Convert RoboPianist ``Note.part`` index to Virtuoso-Sharpa fingertip index.

    RoboPianist stores right-hand fingers as ``0..4`` (thumb..pinky) and left-hand
    fingers as ``5..9`` (thumb..pinky). Virtuoso-Sharpa uses ``0..4`` for left
    hand (thumb..pinky) and ``5..9`` for right hand (thumb..pinky).
    """
    if 0 <= part <= 4:
        return part + 5
    if 5 <= part <= 9:
        return part - 5
    return -1


# ---------------------------------------------------------------------------
# Pure-Python NoteSequence protobuf wire-format decoder (zero external deps)
# ---------------------------------------------------------------------------

def _read_varint(buf: bytes, pos: int) -> tuple[int, int]:
    result = 0
    shift = 0
    while True:
        if pos >= len(buf):
            raise ValueError("Truncated varint in protobuf payload")
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if not (b & 0x80):
            return result, pos
        shift += 7
        if shift > 64:
            raise ValueError("Malformed varint in protobuf payload")


def _skip_field(buf: bytes, pos: int, wire_type: int) -> int:
    if wire_type == 0:  # varint
        _, pos = _read_varint(buf, pos)
        return pos
    if wire_type == 1:  # 64-bit
        return pos + 8
    if wire_type == 2:  # length-delimited
        length, pos = _read_varint(buf, pos)
        return pos + length
    if wire_type == 5:  # 32-bit
        return pos + 4
    raise ValueError(f"Unsupported protobuf wire type: {wire_type}")


def _decode_signed_int32(val: int) -> int:
    val &= 0xFFFFFFFF
    if val >= 0x80000000:
        return val - 0x100000000
    return val


def _parse_note_msg(buf: bytes) -> NoteEvent | None:
    pos = 0
    n = len(buf)
    pitch = -1
    velocity = 80
    start_time = 0.0
    end_time = 0.0
    part = -1
    has_part = False

    while pos < n:
        tag, pos = _read_varint(buf, pos)
        field_num = tag >> 3
        wire_type = tag & 0x07
        if field_num == 3 and wire_type == 0:
            v, pos = _read_varint(buf, pos)
            pitch = _decode_signed_int32(v)
        elif field_num == 4 and wire_type == 0:
            v, pos = _read_varint(buf, pos)
            velocity = _decode_signed_int32(v)
        elif field_num == 5 and wire_type == 1:
            (start_time,) = struct.unpack_from("<d", buf, pos)
            pos += 8
        elif field_num == 6 and wire_type == 1:
            (end_time,) = struct.unpack_from("<d", buf, pos)
            pos += 8
        elif field_num == 8 and wire_type == 0:
            v, pos = _read_varint(buf, pos)
            part = _decode_signed_int32(v)
            has_part = True
        else:
            pos = _skip_field(buf, pos, wire_type)

    if not (MIDI_A0 <= pitch <= MIDI_C8):
        return None
    if end_time <= start_time:
        end_time = start_time + DT_CTRL
    tip_idx = robopianist_part_to_tip_idx(part) if has_part else -1
    return NoteEvent(
        key=pitch - MIDI_A0,
        start_time=float(start_time),
        end_time=float(end_time),
        velocity=max(1, min(127, int(velocity))),
        tip_idx=tip_idx,
    )


def _parse_cc_msg(buf: bytes) -> ControlChangeEvent:
    pos = 0
    n = len(buf)
    cc_time = 0.0
    cc_num = 0
    cc_val = 0
    while pos < n:
        tag, pos = _read_varint(buf, pos)
        field_num = tag >> 3
        wire_type = tag & 0x07
        if field_num == 1 and wire_type == 1:
            (cc_time,) = struct.unpack_from("<d", buf, pos)
            pos += 8
        elif field_num == 2 and wire_type == 0:
            v, pos = _read_varint(buf, pos)
            cc_num = _decode_signed_int32(v)
        elif field_num == 3 and wire_type == 0:
            v, pos = _read_varint(buf, pos)
            cc_val = _decode_signed_int32(v)
        else:
            pos = _skip_field(buf, pos, wire_type)
    return ControlChangeEvent(time=float(cc_time), control_number=cc_num, control_value=cc_val)


def parse_notesequence_proto(raw_bytes: bytes) -> tuple[list[NoteEvent], list[ControlChangeEvent], float]:
    """Parse a serialized Magenta/RoboPianist ``NoteSequence`` binary protobuf.

    Returns ``(notes, control_changes, total_time)``.
    """
    pos = 0
    n = len(raw_bytes)
    notes: list[NoteEvent] = []
    ccs: list[ControlChangeEvent] = []
    total_time = 0.0

    while pos < n:
        tag, pos = _read_varint(raw_bytes, pos)
        field_num = tag >> 3
        wire_type = tag & 0x07
        if field_num == 6 and wire_type == 2:
            length, pos = _read_varint(raw_bytes, pos)
            note = _parse_note_msg(raw_bytes[pos : pos + length])
            if note is not None:
                notes.append(note)
            pos += length
        elif field_num == 14 and wire_type == 2:
            length, pos = _read_varint(raw_bytes, pos)
            ccs.append(_parse_cc_msg(raw_bytes[pos : pos + length]))
            pos += length
        elif field_num == 11 and wire_type == 1:
            (total_time,) = struct.unpack_from("<d", raw_bytes, pos)
            pos += 8
        else:
            pos = _skip_field(raw_bytes, pos, wire_type)

    if notes and total_time <= 0.0:
        total_time = max(note.end_time for note in notes)
    return notes, ccs, total_time


def _validate_and_fix_hand_mapping(notes: list[NoteEvent]) -> list[NoteEvent]:
    """Sanity-check bimanual finger assignments (L=0..4 should be lower pitch than R=5..9).

    If every note has unassigned fingerings (e.g. from a raw MIDI without ``part``),
    assign clean ergonomic bimanual fingerings automatically.
    """
    assigned = [n for n in notes if 0 <= n.tip_idx < NUM_FINGERTIPS]
    if not assigned:
        return _assign_ergonomic_fingerings(notes)

    left_keys = [n.key for n in assigned if 0 <= n.tip_idx <= 4]
    right_keys = [n.key for n in assigned if 5 <= n.tip_idx <= 9]
    if left_keys and right_keys:
        mean_l = sum(left_keys) / len(left_keys)
        mean_r = sum(right_keys) / len(right_keys)
        # If left hand pitches are significantly higher than right hand, swap 0..4 <-> 5..9
        if mean_l > mean_r + 3.0:
            swapped: list[NoteEvent] = []
            for n in notes:
                if 0 <= n.tip_idx <= 4:
                    tip = n.tip_idx + 5
                elif 5 <= n.tip_idx <= 9:
                    tip = n.tip_idx - 5
                else:
                    tip = -1
                swapped.append(
                    NoteEvent(
                        key=n.key,
                        start_time=n.start_time,
                        end_time=n.end_time,
                        velocity=n.velocity,
                        tip_idx=tip,
                    )
                )
            return swapped
    return notes


def _assign_ergonomic_fingerings(notes: list[NoteEvent]) -> list[NoteEvent]:
    """Fallback ergonomic bimanual finger assignment around middle C (key 39)."""
    out: list[NoteEvent] = []
    # Split around C4 (key 39): keys < 39 -> left hand (0..4), keys >= 39 -> right hand (5..9)
    # Left hand thumb (0) is highest pitch, pinky (4) is lowest.
    # Right hand thumb (5) is lowest pitch, pinky (9) is highest.
    left_map = {27: 4, 29: 3, 31: 2, 32: 1, 34: 1, 36: 0, 38: 0}
    right_map = {39: 5, 41: 6, 43: 7, 44: 7, 46: 8, 48: 9}
    for n in notes:
        if n.key < 39:
            if n.key in left_map:
                tip = left_map[n.key]
            else:
                # Map [24..38] -> pinky(4)..thumb(0)
                idx = max(0, min(4, int(round((38 - n.key) / 3.0))))
                tip = idx
        else:
            if n.key in right_map:
                tip = right_map[n.key]
            else:
                # Map [39..55] -> thumb(5)..pinky(9)
                idx = max(0, min(4, int(round((n.key - 39) / 2.5))))
                tip = 5 + idx
        out.append(
            NoteEvent(
                key=n.key,
                start_time=n.start_time,
                end_time=n.end_time,
                velocity=n.velocity,
                tip_idx=tip,
            )
        )
    return out


def _trim_silence(
    notes: list[NoteEvent],
    ccs: list[ControlChangeEvent],
    lead_in_sec: float = 0.0,
) -> tuple[list[NoteEvent], list[ControlChangeEvent], float]:
    """Shift timeline so first note begins at ``lead_in_sec`` while preserving active CC state."""
    if not notes:
        return [], [], 0.0
    t0 = min(n.start_time for n in notes)
    shift = t0 - lead_in_sec
    trimmed_notes = [
        NoteEvent(
            key=n.key,
            start_time=max(0.0, n.start_time - shift),
            end_time=max(DT_CTRL, n.end_time - shift),
            velocity=n.velocity,
            tip_idx=n.tip_idx,
        )
        for n in notes
    ]

    # Preserve the latest CC64 value active at or before t0
    last_cc64_before: ControlChangeEvent | None = None
    trimmed_ccs: list[ControlChangeEvent] = []
    for cc in sorted(ccs, key=lambda c: c.time):
        if cc.time <= t0:
            if cc.control_number == 64:
                last_cc64_before = cc
        else:
            trimmed_ccs.append(
                ControlChangeEvent(
                    time=max(0.0, cc.time - shift),
                    control_number=cc.control_number,
                    control_value=cc.control_value,
                )
            )
    if last_cc64_before is not None:
        trimmed_ccs.insert(
            0,
            ControlChangeEvent(
                time=0.0,
                control_number=64,
                control_value=last_cc64_before.control_value,
            ),
        )

    total_time = max(n.end_time for n in trimmed_notes)
    return trimmed_notes, trimmed_ccs, total_time


# ---------------------------------------------------------------------------
# Built-in fallback TwinkleTwinkleRousseau bimanual arrangement
# ---------------------------------------------------------------------------

def _builtin_twinkle_twinkle_rousseau() -> tuple[list[NoteEvent], list[ControlChangeEvent], float]:
    """Authentic bimanual C-major arrangement of Twinkle Twinkle (Rousseau style).

    Used ONLY when neither ``robopianist`` nor a cached/downloaded ``.proto`` is
    available. Features the full A-B-A theme (48 quarter beats at ~112 BPM,
    ~25.7 seconds) with ground-truth left-hand accompaniment (C3-C4) and
    right-hand melody (C4-A4) fingerings.
    """
    beat = 0.50  # 120 BPM quarter note = 0.50 s -> 24.0 s total
    gate = 0.88  # slight articulation gap between repeated notes

    # Piano key helper: C4 = MIDI 60 -> key 39
    def k(name: str) -> int:
        names = {"C": 0, "C#": 1, "D": 2, "D#": 3, "E": 4, "F": 5, "F#": 6, "G": 7, "G#": 8, "A": 9, "A#": 10, "B": 11}
        octave = int(name[-1])
        pitch_cls = name[:-1]
        midi = 12 * (octave + 1) + names[pitch_cls]
        return midi - MIDI_A0

    # Right hand melody (tip_idx: 5=R thumb, 6=R index, 7=R middle, 8=R ring, 9=R pinky)
    # Format: (beat_start, duration_beats, note_name, tip_idx, velocity)
    rh_score: list[tuple[float, float, str, int, int]] = [
        # Phrase A1 (bars 1-4): C C G G | A A G - | F F E E | D D C -
        (0, 1, "C4", 5, 86), (1, 1, "C4", 5, 84), (2, 1, "G4", 8, 90), (3, 1, "G4", 8, 88),
        (4, 1, "A4", 9, 92), (5, 1, "A4", 9, 90), (6, 2, "G4", 8, 88),
        (8, 1, "F4", 7, 86), (9, 1, "F4", 7, 84), (10, 1, "E4", 6, 86), (11, 1, "E4", 6, 84),
        (12, 1, "D4", 6, 84), (13, 1, "D4", 6, 82), (14, 2, "C4", 5, 86),
        # Phrase B (bars 5-8): G G F F | E E D - | G G F F | E E D -
        (16, 1, "G4", 8, 90), (17, 1, "G4", 8, 88), (18, 1, "F4", 7, 86), (19, 1, "F4", 7, 84),
        (20, 1, "E4", 6, 86), (21, 1, "E4", 6, 84), (22, 2, "D4", 5, 82),
        (24, 1, "G4", 8, 90), (25, 1, "G4", 8, 88), (26, 1, "F4", 7, 86), (27, 1, "F4", 7, 84),
        (28, 1, "E4", 6, 86), (29, 1, "E4", 6, 84), (30, 2, "D4", 5, 82),
        # Phrase A2 (bars 9-12): C C G G | A A G - | F F E E | D D C -
        (32, 1, "C4", 5, 86), (33, 1, "C4", 5, 84), (34, 1, "G4", 8, 90), (35, 1, "G4", 8, 88),
        (36, 1, "A4", 9, 92), (37, 1, "A4", 9, 90), (38, 2, "G4", 8, 88),
        (40, 1, "F4", 7, 86), (41, 1, "F4", 7, 84), (42, 1, "E4", 6, 86), (43, 1, "E4", 6, 84),
        (44, 1, "D4", 6, 84), (45, 1, "D4", 6, 82), (46, 2, "C4", 5, 88),
    ]

    # Left hand Mozart/Rousseau accompaniment (tip_idx: 0=L thumb, 1=L index, 2=L middle, 3=L ring, 4=L pinky)
    lh_score: list[tuple[float, float, str, int, int]] = [
        # Bars 1-4
        (0, 1, "C3", 4, 72), (1, 1, "G3", 1, 66), (2, 1, "E3", 2, 70), (3, 1, "G3", 1, 66),
        (4, 1, "F3", 2, 72), (5, 1, "A3", 0, 68), (6, 1, "E3", 2, 70), (7, 1, "G3", 1, 66),
        (8, 1, "D3", 3, 70), (9, 1, "G3", 1, 66), (10, 1, "C3", 4, 72), (11, 1, "G3", 1, 66),
        (12, 1, "F3", 2, 70), (13, 1, "G3", 1, 68), (14, 2, "C3", 4, 74),
        # Bars 5-8
        (16, 1, "E3", 2, 70), (17, 1, "G3", 1, 66), (18, 1, "D3", 3, 70), (19, 1, "G3", 1, 66),
        (20, 1, "C3", 4, 72), (21, 1, "G3", 1, 66), (22, 2, "G3", 1, 70),
        (24, 1, "E3", 2, 70), (25, 1, "G3", 1, 66), (26, 1, "D3", 3, 70), (27, 1, "G3", 1, 66),
        (28, 1, "C3", 4, 72), (29, 1, "G3", 1, 66), (30, 2, "G3", 1, 70),
        # Bars 9-12
        (32, 1, "C3", 4, 72), (33, 1, "G3", 1, 66), (34, 1, "E3", 2, 70), (35, 1, "G3", 1, 66),
        (36, 1, "F3", 2, 72), (37, 1, "A3", 0, 68), (38, 1, "E3", 2, 70), (39, 1, "G3", 1, 66),
        (40, 1, "D3", 3, 70), (41, 1, "G3", 1, 66), (42, 1, "C3", 4, 72), (43, 1, "G3", 1, 66),
        (44, 1, "F3", 2, 70), (45, 1, "G3", 1, 68), (46, 2, "C3", 4, 76),
    ]

    notes: list[NoteEvent] = []
    for start_b, dur_b, pitch_name, tip, vel in rh_score + lh_score:
        t_start = start_b * beat
        t_end = t_start + dur_b * beat * gate
        notes.append(NoteEvent(key=k(pitch_name), start_time=t_start, end_time=t_end, velocity=vel, tip_idx=tip))

    notes.sort(key=lambda e: (e.start_time, e.key))
    # Gentle bar-aligned sustain pedal changes
    ccs: list[ControlChangeEvent] = []
    for bar in range(12):
        ccs.append(ControlChangeEvent(time=bar * 4 * beat, control_number=64, control_value=127))
        ccs.append(ControlChangeEvent(time=(bar * 4 + 3.85) * beat, control_number=64, control_value=0))
    total_time = 48 * beat
    return notes, ccs, total_time


# ---------------------------------------------------------------------------
# SongData: GPU-resident 50 Hz score tensors and fast batched lookahead
# ---------------------------------------------------------------------------

class SongData:
    """GPU-resident 50 Hz piano score representation with batched lookahead.

    All score tensors are stored on ``device`` with zero-padded tails so batched
    lookahead and step target indexing never go out of bounds.
    """

    def __init__(
        self,
        name: str,
        notes: Sequence[NoteEvent],
        control_changes: Sequence[ControlChangeEvent],
        total_time: float,
        key_press_pos: torch.Tensor,
        device: str | torch.device = "cpu",
        dt: float = DT_CTRL,
        source: str = "unknown",
    ) -> None:
        if key_press_pos.shape != (NUM_KEYS, 3):
            raise ValueError(f"Expected key_press_pos shape ({NUM_KEYS}, 3), got {tuple(key_press_pos.shape)}")

        self.name = name
        self.source = source
        self.dt = float(dt)
        self.device = torch.device(device)
        self.notes: list[NoteEvent] = list(notes)
        self.control_changes: list[ControlChangeEvent] = list(control_changes)

        self.key_press_pos = key_press_pos.to(device=self.device, dtype=torch.float32).contiguous()

        max_note_end = max((n.end_time for n in self.notes), default=dt)
        self.duration_sec = float(max(total_time, max_note_end))
        self.num_steps = max(1, int(math.ceil(self.duration_sec / self.dt)))

        # Pad tail by KEY_LOOKAHEAD_STEPS + 1 so clamped step_idx == num_steps
        # and maximum lookahead offset remain strictly within bounds.
        self._pad_steps = KEY_LOOKAHEAD_STEPS + 1
        total_rows = self.num_steps + self._pad_steps

        due_keys = torch.zeros((total_rows, NUM_KEYS), dtype=torch.float32)
        held_keys = torch.zeros((total_rows, NUM_KEYS), dtype=torch.float32)
        note_onset = torch.zeros((total_rows, NUM_KEYS), dtype=torch.bool)
        sustain = torch.zeros((total_rows,), dtype=torch.float32)
        fingertip_key_idx = torch.full((total_rows, NUM_FINGERTIPS), -1, dtype=torch.int64)

        # Sort notes chronologically so later notes win on overlapping finger assignments
        sorted_notes = sorted(self.notes, key=lambda n: (n.start_time, n.key))
        onset_steps_by_key: list[tuple[int, int]] = []

        for note in sorted_notes:
            if not (0 <= note.key < NUM_KEYS):
                continue
            s0 = int(round(note.start_time / self.dt))
            s1 = int(round(note.end_time / self.dt))
            s0 = max(0, min(self.num_steps - 1, s0))
            s1 = max(s0 + 1, min(self.num_steps, s1))

            due_keys[s0:s1, note.key] = 1.0
            note_onset[s0, note.key] = True
            onset_steps_by_key.append((s0, note.key))
            if s1 > s0 + 1:
                held_keys[s0 + 1 : s1, note.key] = 1.0

            if 0 <= note.tip_idx < NUM_FINGERTIPS:
                fingertip_key_idx[s0:s1, note.tip_idx] = note.key

        # Guarantee that any step where a new note starts is NOT marked as held_keys
        for s0, key in onset_steps_by_key:
            held_keys[s0, key] = 0.0

        # Discretize sustain pedal (MIDI CC 64)
        sustain_events = sorted(
            (cc for cc in self.control_changes if cc.control_number == 64),
            key=lambda c: c.time,
        )
        if sustain_events:
            active_sustain = False
            ev_idx = 0
            n_ev = len(sustain_events)
            for t in range(self.num_steps):
                t_sec = t * self.dt
                while ev_idx < n_ev and sustain_events[ev_idx].time <= t_sec + 1e-9:
                    active_sustain = sustain_events[ev_idx].control_value >= 64
                    ev_idx += 1
                if active_sustain:
                    sustain[t] = 1.0

        fingertip_active = (fingertip_key_idx >= 0).to(torch.float32)

        key_pos_cpu = self.key_press_pos.detach().cpu()
        safe_idx = fingertip_key_idx.clamp(min=0)
        fingertip_target_pos = key_pos_cpu[safe_idx] * fingertip_active.unsqueeze(-1)

        # Store padded backing tensors on target device
        self._due_keys_padded = due_keys.to(self.device)
        self._held_keys_padded = held_keys.to(self.device)
        self._note_onset_padded = note_onset.to(self.device)
        self._sustain_padded = sustain.to(self.device)
        self._fingertip_key_idx_padded = fingertip_key_idx.to(self.device)
        self._fingertip_active_padded = fingertip_active.to(self.device)
        self._fingertip_target_pos_padded = fingertip_target_pos.to(self.device)

        # Pre-packed [total_rows, 10, 4] tensor for single-gather fingertip lookahead
        self._tip_features_padded = torch.cat(
            [self._fingertip_active_padded.unsqueeze(-1), self._fingertip_target_pos_padded],
            dim=-1,
        ).contiguous()

        # Precomputed lookahead index offsets
        self._key_offsets = (
            torch.arange(KEY_LOOKAHEAD_FRAMES, device=self.device, dtype=torch.long) * KEY_LOOKAHEAD_STRIDE
        )
        self._tip_offsets = (
            torch.arange(TIP_LOOKAHEAD_FRAMES, device=self.device, dtype=torch.long) * TIP_LOOKAHEAD_STRIDE
        )

    # Public unpadded [T, ...] views matching the spec
    @property
    def due_keys(self) -> torch.Tensor:
        return self._due_keys_padded[: self.num_steps]

    @property
    def held_keys(self) -> torch.Tensor:
        return self._held_keys_padded[: self.num_steps]

    @property
    def note_onset(self) -> torch.Tensor:
        return self._note_onset_padded[: self.num_steps]

    @property
    def sustain(self) -> torch.Tensor:
        return self._sustain_padded[: self.num_steps]

    @property
    def fingertip_key_idx(self) -> torch.Tensor:
        return self._fingertip_key_idx_padded[: self.num_steps]

    @property
    def fingertip_active(self) -> torch.Tensor:
        return self._fingertip_active_padded[: self.num_steps]

    @property
    def fingertip_target_pos(self) -> torch.Tensor:
        return self._fingertip_target_pos_padded[: self.num_steps]

    def __len__(self) -> int:
        return self.num_steps

    def to(self, device: str | torch.device) -> "SongData":
        """Move all score tensors to ``device`` in-place and return ``self``."""
        target = torch.device(device)
        if target == self.device:
            return self
        self.device = target
        self.key_press_pos = self.key_press_pos.to(target)
        self._due_keys_padded = self._due_keys_padded.to(target)
        self._held_keys_padded = self._held_keys_padded.to(target)
        self._note_onset_padded = self._note_onset_padded.to(target)
        self._sustain_padded = self._sustain_padded.to(target)
        self._fingertip_key_idx_padded = self._fingertip_key_idx_padded.to(target)
        self._fingertip_active_padded = self._fingertip_active_padded.to(target)
        self._fingertip_target_pos_padded = self._fingertip_target_pos_padded.to(target)
        self._tip_features_padded = self._tip_features_padded.to(target)
        self._key_offsets = self._key_offsets.to(target)
        self._tip_offsets = self._tip_offsets.to(target)
        return self

    def get_lookahead(self, step_idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return batched future key and fingertip lookahead tensors.

        Args:
            step_idx: Integer tensor of shape ``[B]`` (control step indices).

        Returns:
            Tuple ``(lookahead_keys, lookahead_tips)`` with shapes:
            - ``lookahead_keys``: ``[B, 1056]`` (12 frames × 88 keys, stride 4 = 0.96 s)
            - ``lookahead_tips``: ``[B, 320]`` (8 frames × 10 tips × 4 ``(active, x, y, z)``, stride 2 = 0.32 s)
        """
        idx = step_idx.to(device=self.device, dtype=torch.long)
        squeeze = idx.ndim == 0
        if squeeze:
            idx = idx.unsqueeze(0)
        idx = idx.clamp(0, self.num_steps)
        batch_size = idx.shape[0]

        key_steps = idx.unsqueeze(1) + self._key_offsets.unsqueeze(0)  # [B, 12]
        tip_steps = idx.unsqueeze(1) + self._tip_offsets.unsqueeze(0)  # [B, 8]

        lookahead_keys = self._due_keys_padded[key_steps].reshape(batch_size, -1)
        lookahead_tips = self._tip_features_padded[tip_steps].reshape(batch_size, -1)

        if squeeze:
            return lookahead_keys.squeeze(0), lookahead_tips.squeeze(0)
        return lookahead_keys, lookahead_tips

    def get_step_targets(self, step_idx: torch.Tensor) -> dict[str, torch.Tensor]:
        """Return batched per-step ground-truth targets for reward computation.

        Args:
            step_idx: Integer tensor of shape ``[B]``.

        Returns:
            Dict with keys: ``due_keys [B, 88]``, ``held_keys [B, 88]``,
            ``note_onset [B, 88]``, ``fingertip_active [B, 10]``,
            ``fingertip_target_pos [B, 10, 3]``, ``sustain [B]``.
        """
        idx = step_idx.to(device=self.device, dtype=torch.long)
        squeeze = idx.ndim == 0
        if squeeze:
            idx = idx.unsqueeze(0)
        idx = idx.clamp(0, self.num_steps)

        targets = {
            "due_keys": self._due_keys_padded[idx],
            "held_keys": self._held_keys_padded[idx],
            "note_onset": self._note_onset_padded[idx],
            "fingertip_active": self._fingertip_active_padded[idx],
            "fingertip_target_pos": self._fingertip_target_pos_padded[idx],
            "sustain": self._sustain_padded[idx],
        }
        if squeeze:
            return {k: v.squeeze(0) for k, v in targets.items()}
        return targets

    def summary(self) -> dict[str, Any]:
        """Return human-readable statistics for logging and verification."""
        lh_notes = sum(1 for n in self.notes if 0 <= n.tip_idx <= 4)
        rh_notes = sum(1 for n in self.notes if 5 <= n.tip_idx <= 9)
        keys_used = sorted({n.key for n in self.notes})
        active_frames = int(self.due_keys.any(dim=-1).sum().item())
        return {
            "name": self.name,
            "source": self.source,
            "num_steps": self.num_steps,
            "duration_sec": round(self.duration_sec, 3),
            "control_hz": CONTROL_HZ,
            "num_notes": len(self.notes),
            "left_hand_notes": lh_notes,
            "right_hand_notes": rh_notes,
            "unique_keys": len(keys_used),
            "min_key": keys_used[0] if keys_used else -1,
            "max_key": keys_used[-1] if keys_used else -1,
            "active_frames": active_frames,
            "sustain_frames": int((self.sustain > 0.5).sum().item()),
        }


# ---------------------------------------------------------------------------
# TwinkleTwinkleRousseau Loader
# ---------------------------------------------------------------------------

def _load_from_json(path: Path) -> tuple[list[NoteEvent], list[ControlChangeEvent], float]:
    data = json.loads(path.read_text(encoding="utf-8"))
    notes = [
        NoteEvent(
            key=int(n["key"]),
            start_time=float(n["start_time"]),
            end_time=float(n["end_time"]),
            velocity=int(n.get("velocity", 80)),
            tip_idx=int(n.get("tip_idx", -1)),
        )
        for n in data["notes"]
    ]
    ccs = [
        ControlChangeEvent(
            time=float(c["time"]),
            control_number=int(c["control_number"]),
            control_value=int(c["control_value"]),
        )
        for c in data.get("control_changes", [])
    ]
    total_time = float(data.get("total_time", 0.0))
    return notes, ccs, total_time


def _save_to_json(
    path: Path,
    notes: Sequence[NoteEvent],
    ccs: Sequence[ControlChangeEvent],
    total_time: float,
    source: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "name": "TwinkleTwinkleRousseau",
        "source": source,
        "total_time": total_time,
        "notes": [
            {
                "key": n.key,
                "start_time": n.start_time,
                "end_time": n.end_time,
                "velocity": n.velocity,
                "tip_idx": n.tip_idx,
            }
            for n in notes
        ],
        "control_changes": [
            {
                "time": c.time,
                "control_number": c.control_number,
                "control_value": c.control_value,
            }
            for c in ccs
        ],
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _try_load_robopianist_package(
    cache_dir: Path,
) -> tuple[list[NoteEvent], list[ControlChangeEvent], float, str] | None:
    try:
        from robopianist import music as rp_music  # type: ignore
    except Exception:
        return None

    try:
        midi = rp_music.load("TwinkleTwinkleRousseau")
        midi = midi.trim_silence()
        seq = midi.seq
        # Cache raw proto for fast, dependency-free future loads
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            (cache_dir / CACHED_PROTO_NAME).write_bytes(seq.SerializeToString())
        except Exception:
            pass

        notes: list[NoteEvent] = []
        for n in seq.notes:
            if MIDI_A0 <= n.pitch <= MIDI_C8:
                part = getattr(n, "part", -1)
                notes.append(
                    NoteEvent(
                        key=int(n.pitch) - MIDI_A0,
                        start_time=float(n.start_time),
                        end_time=float(max(n.end_time, n.start_time + DT_CTRL)),
                        velocity=max(1, min(127, int(getattr(n, "velocity", 80)))),
                        tip_idx=robopianist_part_to_tip_idx(int(part)),
                    )
                )
        ccs = [
            ControlChangeEvent(
                time=float(cc.time),
                control_number=int(cc.control_number),
                control_value=int(cc.control_value),
            )
            for cc in getattr(seq, "control_changes", [])
        ]
        total_time = float(getattr(seq, "total_time", 0.0))
        if notes:
            return notes, ccs, total_time, "robopianist_package"
    except Exception:
        return None
    return None


def _try_download_robopianist_proto(cache_dir: Path, timeout: float = 8.0) -> Path | None:
    target = cache_dir / CACHED_PROTO_NAME
    for url in ROBOPIANIST_TWINKLE_URLS:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "virtuoso-sharpa/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read()
            if len(raw) > 64:
                notes, _, _ = parse_notesequence_proto(raw)
                if len(notes) >= 10:
                    cache_dir.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(raw)
                    return target
        except Exception:
            continue
    return None


def _load_twinkle_midi_with_fingering(
    mid_path: Path,
) -> tuple[list[NoteEvent], list[ControlChangeEvent], float]:
    """Load RoboPianist's ``twinkle-twinkle-trimmed.mid`` via ``pretty_midi`` with exact fingerings."""
    import pretty_midi

    pm = pretty_midi.PrettyMIDI(str(mid_path))
    raw_notes = []
    raw_ccs: list[ControlChangeEvent] = []
    for inst in pm.instruments:
        raw_notes.extend(inst.notes)
        for cc in inst.control_changes:
            raw_ccs.append(
                ControlChangeEvent(
                    time=float(cc.time),
                    control_number=int(cc.number),
                    control_value=int(cc.value),
                )
            )

    sorted_notes = sorted(raw_notes, key=lambda n: n.start)
    has_exact_fingering = len(sorted_notes) == len(ROBOPIANIST_TWINKLE_ROUSSEAU_FINGERING)

    notes: list[NoteEvent] = []
    for i, n in enumerate(sorted_notes):
        if MIDI_A0 <= n.pitch <= MIDI_C8:
            part = ROBOPIANIST_TWINKLE_ROUSSEAU_FINGERING[i] if has_exact_fingering else -1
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
    return notes, raw_ccs, total_time


def _find_robopianist_bundled_midi(cache_dir: Path) -> Path | None:
    """Locate ``twinkle-twinkle-trimmed.mid`` inside installed ``robopianist`` package data."""
    try:
        import importlib.util

        spec = importlib.util.find_spec("robopianist")
        if spec is None or not spec.submodule_search_locations:
            return None
        for loc in spec.submodule_search_locations:
            candidate = Path(loc) / "music" / "data" / "rousseau" / CACHED_MIDI_NAME
            if candidate.is_file():
                try:
                    cache_dir.mkdir(parents=True, exist_ok=True)
                    cached = cache_dir / CACHED_MIDI_NAME
                    if not cached.is_file():
                        cached.write_bytes(candidate.read_bytes())
                except Exception:
                    pass
                return candidate
    except Exception:
        return None
    return None


def load_twinkle_twinkle(
    key_press_pos: torch.Tensor,
    device: str | torch.device = "cpu",
    cache_dir: str | Path | None = None,
    allow_download: bool = True,
    lead_in_sec: float = 0.0,
) -> SongData:
    """Load RoboPianist's ``TwinkleTwinkleRousseau`` score with bimanual fingerings.

    Resolution order:
    1. Cached ``assets/songs/twinkle-twinkle-trimmed.mid`` + exact RoboPianist fingerings.
    2. Bundled MIDI inside installed ``robopianist`` package (without requiring ``note_seq``).
    3. Cached ``assets/songs/twinkle_twinkle_rousseau.proto`` (exact RoboPianist proto).
    4. ``robopianist.music.load("TwinkleTwinkleRousseau")`` (if ``note_seq`` is installed).
    5. Cached ``assets/songs/twinkle_twinkle_rousseau.json``.
    6. Remote download from ``google-research/robopianist`` (if ``allow_download=True``).
    7. Built-in authentic bimanual ``TwinkleTwinkleRousseau`` score fallback.
    """
    songs_dir = Path(cache_dir) if cache_dir is not None else DEFAULT_SONGS_DIR
    midi_path = songs_dir / CACHED_MIDI_NAME
    proto_path = songs_dir / CACHED_PROTO_NAME
    json_path = songs_dir / CACHED_JSON_NAME

    notes: list[NoteEvent] = []
    ccs: list[ControlChangeEvent] = []
    total_time = 0.0
    source = "builtin_fallback"

    if midi_path.is_file():
        try:
            notes, ccs, total_time = _load_twinkle_midi_with_fingering(midi_path)
            source = f"robopianist_midi:{midi_path.name}"
        except Exception:
            notes = []

    if not notes:
        bundled_mid = _find_robopianist_bundled_midi(songs_dir)
        if bundled_mid is not None:
            try:
                notes, ccs, total_time = _load_twinkle_midi_with_fingering(bundled_mid)
                source = f"robopianist_bundled:{bundled_mid.name}"
            except Exception:
                notes = []

    if not notes and proto_path.is_file():
        notes, ccs, total_time = parse_notesequence_proto(proto_path.read_bytes())
        source = f"cached_proto:{proto_path.name}"

    if not notes:
        loaded_rp = _try_load_robopianist_package(songs_dir)
        if loaded_rp is not None:
            notes, ccs, total_time, source = loaded_rp
        elif json_path.is_file():
            notes, ccs, total_time = _load_from_json(json_path)
            source = f"cached_json:{json_path.name}"
        elif allow_download:
            downloaded = _try_download_robopianist_proto(songs_dir)
            if downloaded is not None:
                notes, ccs, total_time = parse_notesequence_proto(downloaded.read_bytes())
                source = f"downloaded_proto:{downloaded.name}"

    if not notes:
        notes, ccs, total_time = _builtin_twinkle_twinkle_rousseau()
        source = "builtin_twinkle_rousseau"
        try:
            _save_to_json(json_path, notes, ccs, total_time, source=source)
        except Exception:
            pass

    notes = _validate_and_fix_hand_mapping(notes)
    notes, ccs, total_time = _trim_silence(notes, ccs, lead_in_sec=lead_in_sec)

    return SongData(
        name="TwinkleTwinkleRousseau",
        notes=notes,
        control_changes=ccs,
        total_time=total_time,
        key_press_pos=key_press_pos,
        device=device,
        dt=DT_CTRL,
        source=source,
    )


# ---------------------------------------------------------------------------
# Nakamura / Parncutt DP Bimanual Fingering Planner & Rondo Alla Turca Loader
# ---------------------------------------------------------------------------

_BLACK_PCS: frozenset[int] = frozenset({1, 3, 6, 8, 10})

# Ergonomic (min_semitones, ideal_semitones, max_semitones) for finger pairs (a < b)
# in 0..4 (0=thumb, 1=index, 2=middle, 3=ring, 4=pinky).
_FINGER_SPAN_TABLE: dict[tuple[int, int], tuple[int, float, int]] = {
    (0, 1): (1, 3.0, 7),
    (0, 2): (2, 5.0, 9),
    (0, 3): (3, 7.0, 10),
    (0, 4): (4, 9.0, 12),
    (1, 2): (1, 2.0, 4),
    (1, 3): (2, 4.0, 6),
    (1, 4): (3, 6.0, 9),
    (2, 3): (1, 2.0, 4),
    (2, 4): (2, 4.0, 6),
    (3, 4): (1, 2.0, 4),
}


def _dp_plan_single_hand(notes: Sequence[NoteEvent], is_right: bool) -> list[NoteEvent]:
    """Plan ergonomic single-hand fingerings via Nakamura/Parncutt dynamic programming."""
    if not notes:
        return []

    def is_black_pitch(pitch: int) -> bool:
        return (pitch % 12) in _BLACK_PCS

    def valid_chord_states(pitches: list[int]) -> list[tuple[int, ...]]:
        m = len(pitches)
        if m == 1:
            return [(f,) for f in range(5)]
        if m > 5:
            return [tuple(range(5))[:m]]
        cands: list[tuple[int, ...]] = []
        for comb in itertools.combinations(range(5), m):
            fingers = comb if is_right else tuple(reversed(comb))
            ok = True
            for i in range(m):
                for j in range(i + 1, m):
                    dp_st = pitches[j] - pitches[i]
                    fa, fb = (fingers[i], fingers[j]) if is_right else (fingers[j], fingers[i])
                    lo, _, hi = _FINGER_SPAN_TABLE[(fa, fb)]
                    if dp_st < lo or dp_st > hi:
                        ok = False
                        break
                if not ok:
                    break
            if ok:
                cands.append(fingers)
        if not cands:
            for comb in itertools.combinations(range(5), m):
                cands.append(comb if is_right else tuple(reversed(comb)))
        return cands

    def unary_cost(pitches: list[int], fingers: tuple[int, ...]) -> float:
        cost = 0.0
        for p, f in zip(pitches, fingers):
            if is_black_pitch(p):
                if f == 0:
                    cost += 2.6
                elif f == 4:
                    cost += 1.2
            if f == 3:
                cost += 0.15
            elif f == 4:
                cost += 0.25
        m = len(pitches)
        for i in range(m):
            for j in range(i + 1, m):
                dp_st = pitches[j] - pitches[i]
                fa, fb = (fingers[i], fingers[j]) if is_right else (fingers[j], fingers[i])
                _, ideal, _ = _FINGER_SPAN_TABLE[(fa, fb)]
                cost += 0.35 * abs(dp_st - ideal)
        return cost

    sign = 1.0 if is_right else -1.0

    def palm_center(pitches: list[int], fingers: tuple[int, ...]) -> float:
        return sum(p - sign * 1.75 * (f - 2) for p, f in zip(pitches, fingers)) / len(pitches)

    def trans_cost(
        p_prev: list[int],
        f_prev: tuple[int, ...],
        t_prev: float,
        p_cur: list[int],
        f_cur: tuple[int, ...],
        t_cur: float,
    ) -> float:
        dt = max(0.06, t_cur - t_prev)
        speed_w = min(2.2, 0.35 / math.sqrt(dt))
        cost = 0.18 * speed_w * abs(palm_center(p_cur, f_cur) - palm_center(p_prev, f_prev))

        pairs: list[tuple[int, int, int, int]] = []
        if len(p_prev) == 1 and len(p_cur) == 1:
            pairs.append((p_prev[0], f_prev[0], p_cur[0], f_cur[0]))
        else:
            for p2, f2 in zip(p_cur, f_cur):
                i_best = min(range(len(p_prev)), key=lambda idx: abs(p_prev[idx] - p2))
                pairs.append((p_prev[i_best], f_prev[i_best], p2, f2))

        for p1, f1, p2, f2 in pairs:
            dp_st = p2 - p1
            df = f2 - f1
            if dp_st == 0:
                if f1 != f2:
                    cost += 0.6 if dt > 0.25 else 0.15
            elif f1 == f2:
                cost += (4.5 if dt < 0.22 else 2.2) * speed_w + 0.5 * abs(dp_st)
            else:
                if sign * dp_st * df > 0:
                    fa, fb = (f1, f2) if f1 < f2 else (f2, f1)
                    lo, ideal, hi = _FINGER_SPAN_TABLE[(fa, fb)]
                    dist = abs(dp_st)
                    if dist < lo:
                        cost += 2.0 * (lo - dist) * speed_w
                    elif dist > hi:
                        cost += 3.0 * (dist - hi) * speed_w
                    else:
                        cost += 0.22 * abs(dist - ideal) * speed_w
                elif f1 == 0 or f2 == 0:
                    other = f2 if f1 == 0 else f1
                    if other in (1, 2):
                        cost += (1.3 + 0.35 * abs(dp_st)) * speed_w
                    elif other == 3:
                        cost += (2.8 + 0.45 * abs(dp_st)) * speed_w
                    else:
                        cost += (8.0 + 0.8 * abs(dp_st)) * speed_w
                    if (f2 == 0 and is_black_pitch(p2)) or (f1 == 0 and is_black_pitch(p1)):
                        cost += 2.5
                else:
                    cost += 25.0 + 2.0 * abs(dp_st)
        return cost

    sorted_ns = sorted(notes, key=lambda n: (round(n.start_time, 3), n.key))
    events: list[tuple[float, list[NoteEvent]]] = []
    for n in sorted_ns:
        if events and abs(n.start_time - events[-1][0]) <= 0.015:
            events[-1][1].append(n)
        else:
            events.append((n.start_time, [n]))
    for _, ev in events:
        ev.sort(key=lambda n: n.key)

    states = [valid_chord_states([MIDI_A0 + n.key for n in ev]) for _, ev in events]
    p0 = [MIDI_A0 + n.key for n in events[0][1]]
    dp: list[list[float]] = [[unary_cost(p0, f) for f in states[0]]]
    back: list[list[int]] = [[-1] * len(states[0])]

    for i in range(1, len(events)):
        t_prev, ev_prev = events[i - 1]
        t_cur, ev_cur = events[i]
        p_prev = [MIDI_A0 + n.key for n in ev_prev]
        p_cur = [MIDI_A0 + n.key for n in ev_cur]
        row_c: list[float] = []
        row_b: list[int] = []
        for f_cur in states[i]:
            uc = unary_cost(p_cur, f_cur)
            best_c = float("inf")
            best_j = 0
            for j, f_prev in enumerate(states[i - 1]):
                tc = dp[i - 1][j] + trans_cost(p_prev, f_prev, t_prev, p_cur, f_cur, t_cur)
                if tc < best_c:
                    best_c = tc
                    best_j = j
            row_c.append(best_c + uc)
            row_b.append(best_j)
        dp.append(row_c)
        back.append(row_b)

    best_last = min(range(len(dp[-1])), key=lambda j: dp[-1][j])
    path = [0] * len(events)
    path[-1] = best_last
    for i in range(len(events) - 2, -1, -1):
        path[i] = back[i + 1][path[i + 1]]

    out: list[NoteEvent] = []
    for i, (_, ev) in enumerate(events):
        fingers = states[i][path[i]]
        for n, f in zip(ev, fingers):
            tip_idx = (5 + f) if is_right else f
            out.append(
                NoteEvent(
                    key=n.key,
                    start_time=n.start_time,
                    end_time=n.end_time,
                    velocity=n.velocity,
                    tip_idx=tip_idx,
                )
            )
    return out


def plan_bimanual_fingerings_dp(
    left_notes: Sequence[NoteEvent],
    right_notes: Sequence[NoteEvent],
) -> list[NoteEvent]:
    """Compute ergonomic Nakamura/Parncutt DP fingerings for separated L/R hand notes."""
    lh = _dp_plan_single_hand(left_notes, is_right=False)
    rh = _dp_plan_single_hand(right_notes, is_right=True)
    combined = lh + rh
    combined.sort(key=lambda n: (n.start_time, n.key))
    return combined


def _load_rondo_midi_with_dp_fingering(
    mid_path: Path,
) -> tuple[list[NoteEvent], list[ControlChangeEvent], float]:
    """Load a 2-track (RH, LH) MIDI file and compute DP bimanual fingerings."""
    import pretty_midi

    pm = pretty_midi.PrettyMIDI(str(mid_path))
    ccs: list[ControlChangeEvent] = []
    for inst in pm.instruments:
        for cc in inst.control_changes:
            ccs.append(
                ControlChangeEvent(
                    time=float(cc.time),
                    control_number=int(cc.number),
                    control_value=int(cc.value),
                )
            )

    lh_raw: list[NoteEvent] = []
    rh_raw: list[NoteEvent] = []
    if len(pm.instruments) >= 2:
        # Identify higher-pitch instrument as Right Hand, lower-pitch as Left Hand
        means = [
            (sum(n.pitch for n in inst.notes) / max(1, len(inst.notes)), idx)
            for idx, inst in enumerate(pm.instruments)
            if inst.notes
        ]
        means.sort()
        lh_idx = means[0][1]
        for idx, inst in enumerate(pm.instruments):
            target = lh_raw if idx == lh_idx else rh_raw
            for n in inst.notes:
                if MIDI_A0 <= n.pitch <= MIDI_C8:
                    target.append(
                        NoteEvent(
                            key=int(n.pitch) - MIDI_A0,
                            start_time=float(n.start),
                            end_time=float(max(n.end, n.start + DT_CTRL)),
                            velocity=max(1, min(127, int(n.velocity))),
                            tip_idx=-1,
                        )
                    )
    else:
        for inst in pm.instruments:
            for n in inst.notes:
                if MIDI_A0 <= n.pitch <= MIDI_C8:
                    ev = NoteEvent(
                        key=int(n.pitch) - MIDI_A0,
                        start_time=float(n.start),
                        end_time=float(max(n.end, n.start + DT_CTRL)),
                        velocity=max(1, min(127, int(n.velocity))),
                        tip_idx=-1,
                    )
                    (rh_raw if n.pitch >= 64 else lh_raw).append(ev)

    notes = plan_bimanual_fingerings_dp(lh_raw, rh_raw)
    total_time = max((n.end_time for n in notes), default=0.0)
    return notes, ccs, total_time


def load_rondo_alla_turca(
    key_press_pos: torch.Tensor,
    device: str | torch.device = "cpu",
    cache_dir: str | Path | None = None,
    lead_in_sec: float = 0.0,
) -> SongData:
    """Load Mozart's *Rondo Alla Turca* (K. 331, Mov. 3, A-minor exposition, 32.0 s).

    Uses cached Urtext score + Nakamura/Parncutt DP bimanual fingerings from
    ``assets/songs/rondo_alla_turca_fingerings.json`` (or computes DP fingerings
    directly from ``assets/songs/rondo_alla_turca.mid``).
    """
    songs_dir = Path(cache_dir) if cache_dir is not None else DEFAULT_SONGS_DIR
    json_path = songs_dir / RONDO_FINGERING_JSON_NAME
    midi_path = songs_dir / RONDO_MIDI_NAME

    notes: list[NoteEvent] = []
    ccs: list[ControlChangeEvent] = []
    total_time = 0.0
    source = "unknown"

    if json_path.is_file():
        notes, ccs, total_time = _load_from_json(json_path)
        source = f"asap_urtext_dp:{json_path.name}"
    elif midi_path.is_file():
        notes, ccs, total_time = _load_rondo_midi_with_dp_fingering(midi_path)
        source = f"midi_dp:{midi_path.name}"
    else:
        raise FileNotFoundError(
            f"Rondo Alla Turca assets not found in {songs_dir} "
            f"(expected {RONDO_FINGERING_JSON_NAME} or {RONDO_MIDI_NAME})."
        )

    notes = _validate_and_fix_hand_mapping(notes)
    notes, ccs, total_time = _trim_silence(notes, ccs, lead_in_sec=lead_in_sec)

    return SongData(
        name="RondoAllaTurca",
        notes=notes,
        control_changes=ccs,
        total_time=total_time,
        key_press_pos=key_press_pos,
        device=device,
        dt=DT_CTRL,
        source=source,
    )


def load_song(
    name: str,
    key_press_pos: torch.Tensor,
    device: str | torch.device = "cpu",
    **kwargs: Any,
) -> SongData:
    """Dispatch song loading by canonical name (`twinkle_twinkle` | `rondo_alla_turca`)."""
    norm = name.strip().lower().replace("-", "_").replace(" ", "_")
    if norm in ("twinkle_twinkle", "twinkle", "twinkletwinklerousseau", "twinkle_twinkle_rousseau"):
        return load_twinkle_twinkle(key_press_pos=key_press_pos, device=device, **kwargs)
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
        return load_rondo_alla_turca(key_press_pos=key_press_pos, device=device, **kwargs)
    raise ValueError(f"Unknown song {name!r}. Supported songs: {AVAILABLE_SONGS}")


# ---------------------------------------------------------------------------
# RoboPianist-compatible Frame-wise & Onset Note F1 Evaluation
# ---------------------------------------------------------------------------

def _compute_onset_f1(
    pred: torch.Tensor,
    target: torch.Tensor,
    tolerance_steps: int = 2,
) -> tuple[float, float, float]:
    """Compute note-onset Precision, Recall, F1 with ±tolerance_steps window."""
    # pred, target: bool tensors of shape [T, 88]
    if pred.shape[0] == 0:
        return 0.0, 0.0, 0.0

    pred_onsets = torch.zeros_like(pred)
    pred_onsets[0] = pred[0]
    if pred.shape[0] > 1:
        pred_onsets[1:] = pred[1:] & (~pred[:-1])

    tgt_onsets = torch.zeros_like(target)
    tgt_onsets[0] = target[0]
    if target.shape[0] > 1:
        tgt_onsets[1:] = target[1:] & (~target[:-1])

    matched = 0
    total_pred = int(pred_onsets.sum().item())
    total_tgt = int(tgt_onsets.sum().item())

    if total_pred == 0 or total_tgt == 0:
        return 0.0, 0.0, 0.0

    pred_cpu = pred_onsets.cpu()
    tgt_cpu = tgt_onsets.cpu()
    for key in range(pred_cpu.shape[1]):
        p_times = torch.nonzero(pred_cpu[:, key], as_tuple=False).flatten().tolist()
        t_times = torch.nonzero(tgt_cpu[:, key], as_tuple=False).flatten().tolist()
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


@torch.no_grad()
def compute_note_f1(
    p_key_traj: torch.Tensor,
    due_keys: torch.Tensor,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Compute RoboPianist-style frame-wise Precision, Recall, and Note F1.

    Args:
        p_key_traj: Simulated normalized key depression trajectory of shape
            ``[T, 88]`` (or ``[B, T, 88]``).
        due_keys: Ground-truth binary key activation matrix of shape
            ``[T, 88]`` (or ``[B, T, 88]``).
        threshold: Key activation threshold (default ``0.5``).

    Returns:
        Dictionary containing ``precision``, ``recall``, ``f1``,
        ``active_frames``, ``onset_precision``, ``onset_recall``, and ``onset_f1``.
    """
    p = p_key_traj.detach()
    d = due_keys.detach().to(device=p.device)

    if p.ndim == 2 and d.ndim == 2:
        t_len = min(p.shape[0], d.shape[0])
        p = p[:t_len]
        d = d[:t_len]
        pred = p > threshold
        target = d > 0.5
        active_frames = int(target.any(dim=-1).sum().item())
        onset_prec, onset_rec, onset_f1 = _compute_onset_f1(pred, target)
    elif p.ndim == 3 and d.ndim == 3:
        t_len = min(p.shape[1], d.shape[1])
        p = p[:, :t_len]
        d = d[:, :t_len]
        pred = p > threshold
        target = d > 0.5
        active_frames = int(target.any(dim=-1).sum().item())
        # Compute onset F1 averaged over batch
        on_p, on_r, on_f = 0.0, 0.0, 0.0
        bsz = p.shape[0]
        for b in range(bsz):
            op, or_, of = _compute_onset_f1(pred[b], target[b])
            on_p += op
            on_r += or_
            on_f += of
        onset_prec = on_p / max(1, bsz)
        onset_rec = on_r / max(1, bsz)
        onset_f1 = on_f / max(1, bsz)
    else:
        raise ValueError(
            f"Expected 2D [T, 88] or 3D [B, T, 88] tensors, got {tuple(p.shape)} and {tuple(d.shape)}"
        )

    tp = float((pred & target).sum().item())
    fp = float((pred & (~target)).sum().item())
    fn = float(((~pred) & target).sum().item())

    precision = tp / (tp + fp) if (tp + fp) > 0.0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0.0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0.0 else 0.0

    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "active_frames": float(active_frames),
        "onset_precision": float(onset_prec),
        "onset_recall": float(onset_rec),
        "onset_f1": float(onset_f1),
    }
