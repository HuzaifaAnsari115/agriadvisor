import numpy as np
import pytest

from src.config import FEATURES, TARGET
from src.data import clean, split
from src.engine import crop_ranges, fit_score, forward_chain, predict_expert
from src.rules import ADVICE_VAR, GOAL_VAR, build_crop_rules, infer_by_level, static_rules
from tests.synthetic import make_synthetic


@pytest.fixture(scope="module")
def setup():
    df, _ = clean(make_synthetic(100))
    train, test = split(df, seed=42)
    crop_rules = build_crop_rules(train)
    return static_rules() + crop_rules, crop_rules, train, test


def test_matches_level_by_level_inference(setup):
    rules, _, _, test = setup
    for readings in test[FEATURES].head(100).to_dict("records"):
        assert forward_chain(rules, readings).facts == infer_by_level(rules, readings)[0]


def test_rule_order_respects_dependencies(setup):
    rules, _, train, _ = setup
    rice = train[train[TARGET] == "rice"][FEATURES].median().to_dict()
    res = forward_chain(rules, rice)
    pos = {r.id: i for i, r in enumerate(res.fired)}
    assert pos["R1_rainfall_very_high"] < pos["R2_water_abundant"] < pos["R4_drainage"]
    assert len(res.fired) == len(set(pos))            # no rule fires twice
    assert res.cycles >= 2 and res.checks >= len(rules) and res.seconds >= 0


def test_fixpoint_is_stable(setup):
    rules, _, train, _ = setup
    readings = train[FEATURES].iloc[0].to_dict()
    a, b = forward_chain(rules, readings), forward_chain(rules, readings)
    assert a.facts == b.facts and [r.id for r in a.fired] == [r.id for r in b.fired]


def test_missing_readings_do_not_crash_or_fire_crop_rules(setup):
    rules, _, _, _ = setup
    res = forward_chain(rules, {"temperature": 35.0})
    assert ("temp_class", "hot") in res.facts
    assert res.values(GOAL_VAR) == []
    assert any("heat-tolerant" in a for a in res.values(ADVICE_VAR))


def test_trace_is_readable(setup):
    rules, _, train, _ = setup
    tr = forward_chain(rules, train[FEATURES].iloc[0].to_dict()).trace()
    assert tr[0].startswith("1. R1_") and "IF" in tr[0] and "THEN" in tr[0]


def test_expert_prediction(setup):
    rules, crop_rules, train, test = setup
    ranges = crop_ranges(crop_rules)
    assert len(ranges) == 22 and set(ranges["rice"]) == set(FEATURES)
    hits = 0
    for readings, label in zip(test[FEATURES].to_dict("records"), test[TARGET]):
        suit = forward_chain(rules, readings).values(GOAL_VAR)
        hits += predict_expert(ranges, suit, readings)[0] == label
    assert hits / len(test) >= 0.85


def test_no_match_falls_back_to_nearest_crop(setup):
    _, crop_rules, _, _ = setup
    ranges = crop_ranges(crop_rules)
    mid = {f: (ranges["rice"][f][0] + ranges["rice"][f][1]) / 2 for f in FEATURES}
    crop, matched = predict_expert(ranges, [], mid)
    assert crop == "rice" and matched is False
    assert fit_score(ranges["rice"], mid) == pytest.approx(0, abs=1e-9)
