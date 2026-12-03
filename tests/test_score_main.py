"""score.main end to end, with the three models replaced by fakes (see conftest)."""
from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import score

TEXT_A = "नेपाल सुन्दर देश हो।"
TEXT_B = "आज 5 जना आए।"


class FakeASR:
    """Always 'hears' TEXT_A."""

    def __call__(self, w: Any) -> str:
        return TEXT_A


class FakeSpeaker:
    @classmethod
    def from_hparams(cls, *a: Any, **k: Any) -> FakeSpeaker:
        return cls()

    def encode_batch(self, t: Any) -> Any:
        x = t.a[0]
        return type(t)(np.array([[np.abs(x).mean(), x.std(), 1.0]]))


def _save(path: Path, a: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        np.save(f, a.astype(np.float32))


@pytest.fixture
def bench(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Tiny data dir with 2 items, and a system dir: item 0 has speech, item 1 is shorter than 0.1 s."""
    data, out = tmp_path / "data", tmp_path / "sys"
    items = [
        {"id": "000", "prompt_audio": "prompts/a.wav", "real_audio": "real/a.wav", "target_text": TEXT_A},
        {"id": "001", "prompt_audio": "prompts/b.wav", "real_audio": "real/b.wav", "target_text": TEXT_B},
    ]
    data.mkdir()
    (data / "items.jsonl").write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in items), encoding="utf-8")
    t = np.arange(16000) / 16000
    for it in items:
        _save(data / it["prompt_audio"], np.sin(2 * np.pi * 200 * t))
        _save(data / it["real_audio"], np.sin(2 * np.pi * 200 * t))
    _save(out / "000.wav", np.sin(2 * np.pi * 200 * t))
    _save(out / "001.wav", np.zeros(1000))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(score, "MMS", FakeASR)
    sb = types.ModuleType("speechbrain.inference.speaker")
    sb.EncoderClassifier = FakeSpeaker  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "speechbrain", types.ModuleType("speechbrain"))
    monkeypatch.setitem(sys.modules, "speechbrain.inference", types.ModuleType("speechbrain.inference"))
    monkeypatch.setitem(sys.modules, "speechbrain.inference.speaker", sb)
    return tmp_path


def _run(monkeypatch: pytest.MonkeyPatch, *extra: str) -> dict[str, Any]:
    monkeypatch.setattr("sys.argv", ["score.py", "--data", "data", "--audio", "sys", "--name", "toy", *extra])
    score.main()
    with open("results/toy.json", encoding="utf-8") as f:
        return json.load(f)


def test_scores_and_aggregates(bench: Path, monkeypatch: pytest.MonkeyPatch, loaded_paths: list[str]) -> None:
    res = _run(monkeypatch, "--track", "raw")
    a, b = res["rows"]
    ref_a, ref_b = score.norm(TEXT_A), score.norm(TEXT_B)
    assert ref_b == "आज पाँच जना आए"
    assert (a["errors"], a["chars"], a["hyp"]) == (0, len(ref_a), ref_a)
    assert a["sim"] == pytest.approx(1.0) and a["utmos"] == 3.5
    # an output of 0.1 s or less is scored fully wrong, never skipped
    assert (b["errors"], b["chars"], b["hyp"], b["sim"], b["utmos"]) == (len(ref_b), len(ref_b), "", 0.0, 1.0)
    assert res["name"] == "toy" and res["track"] == "raw" and res["n"] == 2
    assert res["cer"] == round(100 * len(ref_b) / (len(ref_a) + len(ref_b)), 2)
    assert res["voice_match"] == round((a["sim"] + 0.0) / 2, 3)
    assert res["utmos"] == round((3.5 + 1.0) / 2, 2)
    assert any(p.endswith("real/a.wav") for p in loaded_paths)
    assert not any("prompts/" in p for p in loaded_paths)


def test_ceiling_compares_against_prompt(bench: Path, monkeypatch: pytest.MonkeyPatch,
                                         loaded_paths: list[str]) -> None:
    _run(monkeypatch, "--ceiling")
    assert any(p.endswith("prompts/a.wav") for p in loaded_paths)
    assert not any("real/" in p for p in loaded_paths)


def test_missing_output_is_an_error(bench: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (bench / "sys" / "001.wav").unlink()
    with pytest.raises(SystemExit, match="missing .*001.wav"):
        _run(monkeypatch)
    assert not (bench / "results" / "toy.json").exists()
