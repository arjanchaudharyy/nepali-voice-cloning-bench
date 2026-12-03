"""pitch_check.f0_median on synthetic signals (numpy only, no ffmpeg)."""
from __future__ import annotations

import math

import numpy as np
import pytest

import pitch_check

SR = pitch_check.SR


def _tone(hz: float, seconds: float = 1.0) -> np.ndarray:
    t = np.arange(int(SR * seconds)) / SR
    return np.sin(2 * np.pi * hz * t).astype(np.float32)


@pytest.mark.parametrize("hz", [100.0, 200.0, 250.0])
def test_pure_tone(hz: float) -> None:
    assert pitch_check.f0_median(_tone(hz)) == pytest.approx(hz, rel=0.01)


def test_harmonics_keep_the_fundamental() -> None:
    x = _tone(160) + 0.5 * _tone(320) + 0.25 * _tone(480)
    assert pitch_check.f0_median(x) == pytest.approx(160, rel=0.01)


def test_silence_and_noise_are_unvoiced() -> None:
    assert math.isnan(pitch_check.f0_median(np.zeros(SR, dtype=np.float32)))
    noise = np.random.default_rng(0).standard_normal(SR).astype(np.float32)
    assert math.isnan(pitch_check.f0_median(noise))


def test_too_short_is_nan() -> None:
    """Ten or fewer voiced frames give no estimate."""
    assert math.isnan(pitch_check.f0_median(_tone(200, seconds=0.1)))
