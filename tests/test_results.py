"""Committed results: file format, per-row scores and the v1.1 headline numbers.

No model runs here. The rows already hold each system's transcript, so CER is recomputed with the
repo's own norm and ed, and the headlines are recomputed with summarize.py.
"""
from __future__ import annotations

import json
import math
import re
import shutil
from pathlib import Path
from typing import Any

import pytest

import score
import summarize
from tests.conftest import ROOT, load_items, result_files

ROW_KEYS = {"id": str, "errors": int, "chars": int, "hyp": str, "sim": float, "utmos": float}
FILES = result_files()
SYSTEMS = ["indicf5", "omnivoice", "swar"]


def _load(p: Path) -> dict[str, Any]:
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def test_expected_result_files_exist() -> None:
    names = {p.stem for p in FILES}
    assert names == {f"{s}_{t}" for s in SYSTEMS for t in ("raw", "clean")} | {"real_recordings"}


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.stem)
def test_result_file_format(path: Path) -> None:
    """The format a submission adds under results/ (README, Submit a system, step 4)."""
    res = _load(path)
    items = load_items()
    assert res["name"] == path.stem
    assert res["track"] in ("raw", "clean")
    assert res["n"] == len(res["rows"]) == 82
    assert [r["id"] for r in res["rows"]] == [it["id"] for it in items]
    for r in res["rows"]:
        assert set(r) == set(ROW_KEYS)
        for k, t in ROW_KEYS.items():
            assert isinstance(r[k], t) or (t is float and isinstance(r[k], int)), (r["id"], k)
        assert r["errors"] >= 0 and r["chars"] > 0
        assert -1.0 <= r["sim"] <= 1.0
        assert 1.0 <= r["utmos"] <= 5.0


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.stem)
def test_rows_match_recomputed_cer(path: Path) -> None:
    """chars and errors in each row equal norm + ed applied to the target text and the stored transcript."""
    items = {it["id"]: it for it in load_items()}
    for r in _load(path)["rows"]:
        ref = score.norm(items[r["id"]]["target_text"])
        assert r["chars"] == len(ref), r["id"]
        assert r["errors"] == score.ed(ref, r["hyp"]), r["id"]


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.stem)
def test_headline_numbers_reproduce(path: Path) -> None:
    res = _load(path)
    items = load_items()
    assert res["version"] == "1.1"
    s = summarize.summarize(res["rows"], items)
    assert {k: res[k] for k in s} == s
    assert summarize.per_item(res["rows"]) == res["per_item"]


def test_leaderboard_matches_result_files() -> None:
    board = _load(ROOT / "results" / "leaderboard.json")
    assert set(board) == {p.stem for p in FILES}
    for p in FILES:
        res = _load(p)
        assert board[p.stem] == {k: res[k] for k in ("name", "track", "n_pairs", "cer", "voice_match", "utmos",
                                                       "per_item", "version")}


def _readme_table(track: str) -> list[tuple[str, float]]:
    """(system, CER) rows of the README leaderboard table for one track, in printed order."""
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    title = {"clean": "### Clean track", "raw": "### Raw track"}[track]
    section = text.split(title, 1)[1].split("\n\n", 2)[1]
    rows = []
    for line in section.splitlines():
        m = re.match(r"\| (\d+) \| \[(\w+)\].*?\| \**([\d.]+)\** \|", line)
        if m:
            rows.append((m.group(2).lower(), float(m.group(3))))
    return rows


@pytest.mark.parametrize("track", ["clean", "raw"])
def test_readme_ranking_is_by_cer(track: str) -> None:
    """README ranks systems by CER. Its order and values must match leaderboard.json."""
    board = _load(ROOT / "results" / "leaderboard.json")
    ranked = sorted((v["cer"], k.rsplit("_", 1)[0]) for k, v in board.items()
                    if v["track"] == track and k != "real_recordings")
    assert _readme_table(track) == [(name, cer) for cer, name in ranked]


def test_summarize_weights_each_pair_once() -> None:
    items = [
        {"id": "a", "prompt_audio": "p1", "target_text": "x"},
        {"id": "b", "prompt_audio": "p1", "target_text": "x"},
        {"id": "c", "prompt_audio": "p2", "target_text": "y"},
    ]
    rows = [
        {"id": "a", "errors": 0, "chars": 10, "sim": 0.9, "utmos": 4.0},
        {"id": "b", "errors": 4, "chars": 10, "sim": 0.7, "utmos": 2.0},
        {"id": "c", "errors": 10, "chars": 20, "sim": 0.2, "utmos": 1.0},
    ]
    s = summarize.summarize(rows, items)
    assert s["n_pairs"] == 2
    assert s["cer"] == round(100 * (2 + 10) / (10 + 20), 2)  # 40.0
    assert s["voice_match"] == round((0.8 + 0.2) / 2, 3)
    assert s["utmos"] == round((3.0 + 1.0) / 2, 2)
    p = summarize.per_item(rows)
    assert p == {"n": 3, "cer": round(100 * 14 / 40, 2), "voice_match": round(1.8 / 3, 3), "utmos": round(7 / 3, 2)}
    assert not math.isclose(s["cer"], p["cer"])


def _run_summarize(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, with_pitch: bool) -> None:
    shutil.copytree(ROOT / "results", tmp_path / "results")
    if not with_pitch:
        (tmp_path / "results" / "pitch.json").unlink()
    shutil.copy(ROOT / "items.jsonl", tmp_path / "items.jsonl")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", ["summarize.py"])
    summarize.main()


def test_summarize_main_rewrites_results(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Running summarize.py on a copy of results/ reproduces the committed files exactly."""
    _run_summarize(tmp_path, monkeypatch, with_pitch=False)
    for p in FILES + [ROOT / "results" / "leaderboard.json"]:
        assert _load(tmp_path / "results" / p.name) == _load(p), p.name


@pytest.mark.xfail(strict=True, raises=AttributeError,
                   reason="known bug: summarize.main() reads results/pitch.json (a list) as a result file")
def test_summarize_main_with_pitch_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _run_summarize(tmp_path, monkeypatch, with_pitch=True)
