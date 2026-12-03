"""Shared test setup.

score.py imports torch and librosa at module level. CI does not install them, so the tests put light
fakes in sys.modules before score is imported. The fakes do the few tensor operations score.main uses
with numpy, so the scorer's own logic runs for real.
"""
from __future__ import annotations

import contextlib
import json
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


class FakeTensor:
    def __init__(self, a: Any) -> None:
        self.a = np.asarray(a, dtype=np.float64)

    def unsqueeze(self, dim: int) -> FakeTensor:
        return FakeTensor(np.expand_dims(self.a, dim))

    def squeeze(self) -> FakeTensor:
        return FakeTensor(np.squeeze(self.a))

    def to(self, device: str) -> FakeTensor:
        return self

    def __float__(self) -> float:
        return float(self.a)


def _cosine(a: FakeTensor, b: FakeTensor, dim: int = 0) -> FakeTensor:
    x, y = a.a, b.a
    return FakeTensor(float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y))))


class FakeMOS:
    """Stands in for the UTMOS model: always predicts 3.5."""

    def to(self, device: str) -> FakeMOS:
        return self

    def eval(self) -> FakeMOS:
        return self

    def __call__(self, t: FakeTensor, sr: int) -> FakeTensor:
        return FakeTensor(3.5)


def _make_fake_torch() -> types.ModuleType:
    torch = types.ModuleType("torch")
    torch.cuda = types.SimpleNamespace(is_available=lambda: False)  # type: ignore[attr-defined]
    torch.tensor = FakeTensor  # type: ignore[attr-defined]
    torch.no_grad = contextlib.nullcontext  # type: ignore[attr-defined]
    torch.hub = types.SimpleNamespace(load=lambda *a, **k: FakeMOS())  # type: ignore[attr-defined]
    torch.nn = types.SimpleNamespace(functional=types.SimpleNamespace(cosine_similarity=_cosine))  # type: ignore[attr-defined]
    return torch


LOADED: list[str] = []


def _fake_librosa_load(path: str, sr: int) -> tuple[np.ndarray, int]:
    """Test audio files hold a raw numpy array, not real wav data."""
    LOADED.append(path)
    with open(path, "rb") as f:
        return np.load(f), sr


sys.modules["torch"] = _make_fake_torch()
_librosa = types.ModuleType("librosa")
_librosa.load = _fake_librosa_load  # type: ignore[attr-defined]
sys.modules["librosa"] = _librosa


def load_items() -> list[dict[str, Any]]:
    with open(ROOT / "items.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def result_files() -> list[Path]:
    """Per-system result files: every results/*.json except the leaderboard and the pitch table."""
    return sorted(p for p in (ROOT / "results").glob("*.json") if p.stem not in ("leaderboard", "pitch"))


@pytest.fixture
def items() -> list[dict[str, Any]]:
    return load_items()


@pytest.fixture
def loaded_paths() -> list[str]:
    LOADED.clear()
    return LOADED
