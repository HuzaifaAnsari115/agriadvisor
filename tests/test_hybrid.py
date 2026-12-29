import numpy as np
import pandas as pd
import pytest

from src.compare_chaining import run as run_chaining
from src.config import FEATURES, TARGET
from src.data import clean, split
from src.hybrid import CONFIRMED, FLAGGED, HybridAdvisor, rank_candidates
from src.hybrid_eval import PENALTIES, evaluate
from src.models import make_pipeline
from src.rules import build_crop_rules, static_rules
from tests.synthetic import PROFILES, make_synthetic

SVM_GRID = {"clf__C": [10], "clf__gamma": ["scale"]}


class FakeModel:
    """Returns fixed probabilities so ranking logic can be tested exactly."""
    classes_ = np.array(sorted(PROFILES))

    def __init__(self, probs):
        self.p = np.array([[probs.get(c, 0.0) for c in self.classes_]])

    def predict_proba(self, X):
        return self.p


@pytest.fixture(scope="module")
def setup():
    df, _ = clean(make_synthetic(100))
    train, test = split(df, seed=42)
    rules = static_rules() + build_crop_rules(train)
    return df, train, test, rules


def test_statuses_and_reasons(setup):
    _, train, _, rules = setup
    chickpea = train[train[TARGET] == "chickpea"][FEATURES].median().to_dict()
    adv = HybridAdvisor(rules, FakeModel({"rice": 0.6, "maize": 0.3, "chickpea": 0.1}), penalty=1.0)
    res = adv.recommend(chickpea)
    by = {c.crop: c for c in res.candidates}
    assert by["chickpea"].status == CONFIRMED and by["chickpea"].violated == []
    assert by["rice"].status == FLAGGED and by["rice"].violated
    assert res.ml_top1 == "rice" and res.top.crop == "rice" and not res.changed   # penalty 1.0: ML order kept


def test_penalty_lets_rules_demote_a_flagged_crop(setup):
    _, train, _, rules = setup
    chickpea = train[train[TARGET] == "chickpea"][FEATURES].median().to_dict()
    adv = HybridAdvisor(rules, FakeModel({"rice": 0.6, "maize": 0.3, "chickpea": 0.1}), penalty=0.1)
    res = adv.recommend(chickpea)
    assert res.top.crop == "chickpea" and res.changed
    scores = [c.score for c in res.candidates]
    assert scores == sorted(scores, reverse=True)


def test_also_consider_lists_rule_accepted_crops_outside_top_k(setup):
    _, train, _, rules = setup
    rice = train[train[TARGET] == "rice"][FEATURES].median().to_dict()
    res = HybridAdvisor(rules, FakeModel({"maize": 0.5, "chickpea": 0.3, "mothbeans": 0.2})).recommend(rice)
    assert "rice" in res.also_consider


def test_rank_candidates_is_deterministic():
    from src.hybrid import Candidate
    c = [Candidate("a", 0.5, FLAGGED), Candidate("b", 0.4, CONFIRMED)]
    assert [x.crop for x in rank_candidates(c, 1.0)] == ["a", "b"]
    assert [x.crop for x in rank_candidates(c, 0.5)] == ["b", "a"]


def test_hybrid_evaluation_runs_end_to_end(setup, tmp_path):
    df = setup[0]
    res = evaluate(df, seeds=[1], grid=SVM_GRID, results_dir=tmp_path, models_dir=tmp_path, n_jobs=1)
    row = res.iloc[0]
    assert row["accuracy"] > 0.85 and row["penalty"] in PENALTIES
    assert row["fixed_by_rules"] >= 0 and row["broken_by_rules"] >= 0
    assert (tmp_path / "hybrid_config.json").exists() and (tmp_path / "hybrid_penalty_cv.csv").exists()
    assert 0 <= row["top1_confirmed_rate"] <= 1


def test_chaining_comparison_is_consistent(setup):
    df = setup[0]
    res = run_chaining(df, n_cases=10, reps=2)
    assert res["agree"].all() and len(res) == 20
    assert res["backward_cond_evals"].mean() < res["forward_cond_evals"].mean()
