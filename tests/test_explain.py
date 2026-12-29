import re

import pytest

from src.backward import backward_chain
from src.config import FEATURES, TARGET
from src.data import clean, split
from src.explain import (advice_sentences, bands_table, composite_sentences, conds_text, crop_label,
                         crop_range_table, feature_label, rule_to_english)
from src.rules import GOAL_VAR, build_crop_rules, static_rules
from tests.synthetic import make_synthetic

ABBREVIATION = re.compile(r"\b[NPK]\b")


@pytest.fixture(scope="module")
def rules():
    df, _ = clean(make_synthetic(100))
    return static_rules() + build_crop_rules(split(df, seed=42)[0])


def test_full_names_and_units():
    assert [feature_label(f) for f in ("N", "P", "K")] == ["Nitrogen", "Phosphorus", "Potassium"]
    assert feature_label("N", with_unit=True) == "Nitrogen (kg/ha)"
    assert feature_label("ph", with_unit=True) == "Soil pH"
    assert crop_label("kidneybeans") == "Kidney beans" and crop_label("rice") == "Rice"


def test_no_rule_sentence_contains_abbreviations_or_syntax(rules):
    for r in rules:
        text = rule_to_english(r)
        assert not ABBREVIATION.search(text), text
        assert "_class" not in text and " AND " not in text and "THEN" not in text, text


def test_proof_reasons_use_full_names(rules):
    rice = {"N": 80, "P": 48, "K": 40, "temperature": 23.7, "humidity": 82, "ph": 6.4, "rainfall": 236}
    bad = dict(rice, N=300.0, K=0.0)
    res = backward_chain(rules, (GOAL_VAR, "rice"), bad, explain=True)
    joined = " ".join(res.violated)
    assert "Nitrogen" in joined and "Potassium" in joined and "kg/ha" in joined
    assert not ABBREVIATION.search(joined)


def test_level_one_sentence_reads_naturally(rules):
    r = next(x for x in rules if x.id == "R1_temperature_hot")
    assert rule_to_english(r) == "Temperature is hot because Temperature is at least 30 °C."
    r = next(x for x in rules if x.id == "R1_N_medium")
    assert conds_text(r) == "Nitrogen is from 40 up to 80 kg/ha"


def test_tables_and_sentences(rules):
    bands = bands_table(rules)
    assert len(bands) == 23 and set(bands["Reading"]) == {feature_label(f) for f in FEATURES}
    table = crop_range_table(rules)
    assert table.shape == (22, 7) and "Nitrogen (kg/ha)" in table.columns and "–" in table.iloc[0, 0]
    comp = composite_sentences(rules)
    assert any(" or when " in s and s.startswith("Climate is tropical wet") for s in comp)
    adv = advice_sentences(rules)
    assert len(adv) == 11 and adv[0].startswith("Soil nitrogen is low:")
    for s in comp + adv:
        assert not ABBREVIATION.search(s), s
