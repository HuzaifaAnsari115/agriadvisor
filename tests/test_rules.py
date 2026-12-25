import numpy as np
import pytest

from src.config import FEATURES
from src.data import clean, split
from src.rules import (ADVICE_VAR, BINS, GOAL_VAR, build_crop_rules, classify_rules, coverage_report,
                       infer_by_level, load_rule_base, save_crop_rules, static_rules, validate)
from tests.synthetic import make_synthetic


@pytest.fixture(scope="module")
def train():
    df, _ = clean(make_synthetic(100))
    return split(df, seed=42)[0]


def test_rule_base_size_and_validity(train):
    rules = static_rules() + build_crop_rules(train)
    assert len(rules) >= 30
    assert validate(rules) == []


def test_one_crop_rule_per_crop(train):
    crop_rules = build_crop_rules(train)
    assert len(crop_rules) == 22 and len({r.val for r in crop_rules}) == 22


def test_classification_bins_are_exhaustive_and_exclusive():
    rules = classify_rules()
    rng = np.random.default_rng(0)
    for _ in range(500):
        readings = {"N": rng.uniform(0, 140), "P": rng.uniform(0, 145), "K": rng.uniform(0, 205),
                    "temperature": rng.uniform(8, 44), "humidity": rng.uniform(14, 100),
                    "ph": rng.uniform(3.5, 9.9), "rainfall": rng.uniform(20, 300)}
        facts, _ = infer_by_level(rules, readings)
        for feat, (cvar, _) in BINS.items():
            assert sum(1 for v, _x in facts if v == cvar) == 1, (feat, readings[feat])


def test_boundary_values():
    facts, _ = infer_by_level(classify_rules(), {"temperature": 30.0, "N": 40, "ph": 6.0})
    assert ("temp_class", "hot") in facts and ("n_class", "medium") in facts and ("ph_class", "neutral") in facts


def test_inference_chain_gives_crop_and_advice(train):
    rules = static_rules() + build_crop_rules(train)
    rice = train[train["label"] == "rice"][FEATURES].median().to_dict()
    facts, fired = infer_by_level(rules, rice)
    assert (GOAL_VAR, "rice") in facts
    assert ("climate", "temperate_humid") in facts and ("water", "abundant") in facts   # level-2 fired
    assert any(v == ADVICE_VAR for v, _ in facts)                                   # level-4 fired
    assert [r.level for r in fired] == sorted(r.level for r in fired)


def test_coverage_and_save_load_roundtrip(train, tmp_path):
    crop_rules = build_crop_rules(train)
    per_crop, summary = coverage_report(crop_rules, train)
    assert summary["mean_own_rule_recall"] >= 0.8
    save_crop_rules(crop_rules, tmp_path / "c.json")
    assert len(load_rule_base(tmp_path / "c.json")) == len(static_rules()) + 22


def test_validator_catches_problems():
    from src.rules import Cond, Rule
    bad = [Rule("X", 2, (Cond("ghost", "==", "a"),), "v", "w")]
    assert any("no rule produces" in p for p in validate(bad, min_rules=0))
