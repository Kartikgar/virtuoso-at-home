"""Shared pytest fixtures for Virtuoso-Sharpa verification suite."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch


REPO_ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = REPO_ROOT / "assets"
XML_PATH = ASSETS_DIR / "virtuoso_146dof.xml"
METADATA_PATH = ASSETS_DIR / "scene_metadata.json"


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture(scope="session")
def device() -> str:
    return "cuda:0" if torch.cuda.is_available() else "cpu"


@pytest.fixture(scope="session")
def scene_metadata() -> dict:
    if not METADATA_PATH.exists():
        pytest.skip(f"Scene metadata not generated yet: {METADATA_PATH}")
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(scope="session")
def key_press_pos(device: str) -> torch.Tensor:
    if METADATA_PATH.exists():
        with open(METADATA_PATH, "r", encoding="utf-8") as f:
            meta = json.load(f)
        return torch.tensor(meta["key_press_pos"], dtype=torch.float32, device=device)
    # Synthetic piano key positions along Y-axis for standalone unit tests before scene build
    ys = torch.linspace(-0.6, 0.6, 88, dtype=torch.float32, device=device)
    xs = torch.zeros_like(ys)
    zs = torch.full_like(ys, 0.12)
    return torch.stack([xs, ys, zs], dim=-1)


@pytest.fixture(scope="session")
def key_is_black(device: str) -> torch.Tensor:
    if METADATA_PATH.exists():
        with open(METADATA_PATH, "r", encoding="utf-8") as f:
            meta = json.load(f)
        return torch.tensor(meta["key_is_black"], dtype=torch.float32, device=device)
    # Standard 88-key piano pattern starting at A0 (MIDI 21)
    black_mod = {1, 4, 6, 9, 11}  # A#, C#, D#, F#, G# relative to A0=0
    flags = [1.0 if (i % 12) in black_mod else 0.0 for i in range(88)]
    return torch.tensor(flags, dtype=torch.float32, device=device)
