"""The 82-item eval set in items.jsonl matches what the README and scorer expect."""
from __future__ import annotations

import re
from collections import Counter
from typing import Any

from summarize import pair_key

REQUIRED = {
    "id": str, "speaker": str, "prompt_audio": str, "prompt_audio_clean": str, "prompt_text": str,
    "target_text": str, "real_audio": str, "pair": str, "real_other_reader": bool,
}
Items = list[dict[str, Any]]


def test_item_count(items: Items) -> None:
    assert len(items) == 82


def test_required_fields_and_types(items: Items) -> None:
    for it in items:
        assert set(it) == set(REQUIRED), it["id"]
        for k, t in REQUIRED.items():
            assert isinstance(it[k], t), (it["id"], k)
        assert it["prompt_text"].strip() and it["target_text"].strip()


def test_ids_unique_and_sequential(items: Items) -> None:
    ids = [it["id"] for it in items]
    assert len(set(ids)) == len(ids)
    assert ids == [f"{i:03d}" for i in range(82)]


def test_both_tracks_have_a_prompt(items: Items) -> None:
    """Raw track reads prompts/, clean track reads prompts_clean/ with the same file name."""
    for it in items:
        assert re.fullmatch(r"prompts/[\w.-]+\.wav", it["prompt_audio"]), it["id"]
        assert it["prompt_audio_clean"] == "prompts_clean/" + it["prompt_audio"].removeprefix("prompts/")
        assert it["real_audio"].startswith("real/") and it["real_audio"].endswith(".wav")


def test_one_prompt_per_speaker(items: Items) -> None:
    prompts: dict[str, set[str]] = {}
    for it in items:
        prompts.setdefault(it["speaker"], set()).add(it["prompt_audio"])
    assert all(len(p) == 1 for p in prompts.values())


def test_readme_counts(items: Items) -> None:
    """README: 82 items, 64 pairs, 50 sentences, 4 voice groups of 25, 25, 25 and 7 items."""
    assert len({pair_key(it) for it in items}) == 64
    assert len({it["target_text"] for it in items}) == 50
    assert sorted(Counter(it["speaker"] for it in items).values()) == [7, 25, 25, 25]


def test_pair_field_matches_pair_key(items: Items) -> None:
    """The `pair` id and summarize.pair_key must group items the same way."""
    by_field: dict[str, set[tuple[str, str]]] = {}
    by_key: dict[tuple[str, str], set[str]] = {}
    for it in items:
        by_field.setdefault(it["pair"], set()).add(pair_key(it))
        by_key.setdefault(pair_key(it), set()).add(it["pair"])
    assert all(len(v) == 1 for v in by_field.values())
    assert all(len(v) == 1 for v in by_key.values())


def test_repeated_pairs_use_different_real_recordings(items: Items) -> None:
    seen: dict[tuple[str, str], set[str]] = {}
    for it in items:
        reals = seen.setdefault(pair_key(it), set())
        assert it["real_audio"] not in reals, it["id"]
        reals.add(it["real_audio"])
    assert max(Counter(pair_key(it) for it in items).values()) <= 3


def test_real_other_reader_flags(items: Items) -> None:
    """README names items 000, 003 and 020 in group 0_0."""
    flagged = [it for it in items if it["real_other_reader"]]
    assert sorted(it["id"] for it in flagged) == ["000", "003", "020"]
    assert {it["speaker"] for it in flagged} == {"0_0"}
