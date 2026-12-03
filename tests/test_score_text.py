"""score.norm, score.ed and the number expansion they use."""
from __future__ import annotations

import pytest

import nepali_norm
import score


@pytest.mark.parametrize("a,b,d", [
    ("", "", 0), ("abc", "", 3), ("", "abc", 3), ("abc", "abc", 0),
    ("kitten", "sitting", 3), ("नेपाल", "नेपाली", 1), ("ab", "ba", 2),
])
def test_edit_distance(a: str, b: str, d: int) -> None:
    assert score.ed(a, b) == d
    assert score.ed(b, a) == d


def test_norm_strips_punctuation_and_spacing() -> None:
    assert score.norm("  नमस्ते,   संसार। ") == "नमस्ते संसार"
    assert score.norm('"(क)" - ख; ग: घ? ङ!') == "क ख ग घ ङ"
    assert score.norm("क॥ख–ग—घ") == "क ख ग घ"


def test_norm_applies_nfc() -> None:
    decomposed = "क़"  # क + nukta, NFC composes it
    assert score.norm(decomposed) == "क़"


def test_norm_spells_out_digits_in_both_scripts() -> None:
    assert score.norm("२५ जना") == "पच्चिस जना"
    assert score.norm("25 जना") == "पच्चिस जना"
    assert score.norm("३.५") == "तीन दशमलव पाँच"


def test_norm_without_digits_skips_normalizer() -> None:
    """Text with no digits is not passed through the TTS normalizer (abbreviations stay)."""
    assert score.norm("डा. राम") == "डा राम"


def test_number_to_words() -> None:
    w = nepali_norm.number_to_words
    assert w(0) == "शून्य"
    assert w(99) == "उनान्सय"
    assert w(105) == "एक सय पाँच"
    assert w(2083) == "दुई हजार त्र्यासी"
    assert w(125000) == "एक लाख पच्चिस हजार"
    assert w(10**7) == "एक करोड"
    assert w(-3) == "ऋणात्मक तीन"


def test_ordinals() -> None:
    assert nepali_norm.ordinal_to_words(1) == "पहिलो"
    assert nepali_norm.ordinal_to_words(10) == "दशौँ"
    assert nepali_norm.ordinal_to_words(11) == "एघारौँ"


def test_normalize_without_english() -> None:
    def n(s: str) -> str:
        return nepali_norm.normalize(s, english=False)

    assert n("1,25,000") == "एक लाख पच्चिस हजार"
    assert n("50%") == "पचास प्रतिशत"
    assert n("रू 100") == "एक सय रुपैयाँ"
    assert n("5 km") == "पाँच किलोमिटर"
    assert n("1/2") == "आधा"
    assert n("10:30") == "दश बजेर तीस मिनेट"
    assert n("2081-01-15") == "दुई हजार एकासी साल बैशाख पन्ध्र गते"
    assert n("9801234567") == "नौ आठ शून्य एक दुई तीन चार पाँच छ सात"


def test_normalize_is_idempotent() -> None:
    s = "वि.सं. 2081-01-15 मा 50% ले 1,25,000 रू बढ्यो"
    once = nepali_norm.normalize(s, english=False)
    assert nepali_norm.normalize(once, english=False) == once


def test_split_codeswitch() -> None:
    parts = list(nepali_norm.split_codeswitch("म wifi चलाउँछु"))
    assert parts == [("म ", False), ("wifi", True), (" चलाउँछु", False)]
