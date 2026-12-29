import pytest

from src.backward import PROVED, REFUTED, UNKNOWN, backward_chain
from src.config import FEATURES, TARGET
from src.data import clean, split
from src.engine import forward_chain
from src.rules import Cond, GOAL_VAR, Rule, build_crop_rules, static_rules
from tests.synthetic import make_synthetic


@pytest.fixture(scope="module")
def setup():
    df, _ = clean(make_synthetic(100))
    train, test = split(df, seed=42)
    return static_rules() + build_crop_rules(train), train, test


def test_backward_agrees_with_forward_for_every_crop(setup):
    rules, _, test = setup
    crops = sorted(r.val for r in rules if r.var == GOAL_VAR)
    for readings in test[FEATURES].head(60).to_dict("records"):
        suitable = set(forward_chain(rules, readings).values(GOAL_VAR))
        for crop in crops:
            proved = backward_chain(rules, (GOAL_VAR, crop), readings).status == PROVED
            assert proved == (crop in suitable)


def test_explanations_list_every_violated_condition(setup):
    rules, train, _ = setup
    rice = train[train[TARGET] == "rice"][FEATURES].median().to_dict()
    fast = backward_chain(rules, (GOAL_VAR, "chickpea"), rice)
    full = backward_chain(rules, (GOAL_VAR, "chickpea"), rice, explain=True)
    assert fast.status == full.status == REFUTED
    assert len(full.violated) >= len(fast.violated) >= 1
    assert full.cond_evals >= fast.cond_evals
    assert any("above the maximum" in v or "below the minimum" in v for v in full.violated)
    ok = backward_chain(rules, (GOAL_VAR, "rice"), rice, explain=True)
    assert ok.proved and ok.violated == [] and len(ok.satisfied) == 14


def test_missing_readings_give_unknown_and_name_what_is_needed(setup):
    rules, train, _ = setup
    rice = train[train[TARGET] == "rice"][FEATURES].median().to_dict()
    partial = {k: v for k, v in rice.items() if k != "rainfall"}
    res = backward_chain(rules, (GOAL_VAR, "rice"), partial, explain=True)
    assert res.status == UNKNOWN and res.missing == ["rainfall"]
    partial["ph"] = 2.0                                   # a present reading already rules rice out
    assert backward_chain(rules, (GOAL_VAR, "rice"), partial).status == REFUTED


def test_symbolic_subgoals_are_chained():
    rules = static_rules()
    hot_humid = {"temperature": 33.0, "humidity": 90.0}
    cool_dry = {"temperature": 12.0, "humidity": 20.0}
    assert backward_chain(rules, ("climate", "tropical_wet"), hot_humid).status == PROVED
    assert backward_chain(rules, ("climate", "tropical_wet"), cool_dry).status == REFUTED
    assert backward_chain(rules, ("climate", "tropical_wet"), {"humidity": 90.0}).status == UNKNOWN
    assert backward_chain(rules, ("nothing", "here"), hot_humid).status == REFUTED


def test_cycle_guard_does_not_recurse_forever():
    a = Rule("A", 2, (Cond("b", "==", "x"),), "a", "x")
    b = Rule("B", 2, (Cond("a", "==", "x"),), "b", "x")
    assert backward_chain([a, b], ("a", "x"), {}).status == REFUTED


def test_backward_is_cheaper_than_forward_for_one_goal(setup):
    rules, _, test = setup
    f_evals = b_evals = 0
    for readings in test[FEATURES].head(40).to_dict("records"):
        f_evals += forward_chain(rules, readings).cond_evals
        b_evals += backward_chain(rules, (GOAL_VAR, "rice"), readings).cond_evals
    assert b_evals < f_evals
