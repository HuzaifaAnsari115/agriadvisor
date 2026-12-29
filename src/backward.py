"""Backward-chaining prover (Stage 3, Member 1).

Goal-driven: to prove (variable, value) find the rules that conclude it and prove their conditions.
 - numeric condition  -> compare the reading; a missing reading makes the answer UNKNOWN and is reported
                         in `missing` ("the system still needs these readings");
 - symbolic condition -> becomes a sub-goal (e.g. climate = tropical_wet needs temp_class and humidity_class).
Result is PROVED, REFUTED (some condition fails) or UNKNOWN (nothing fails, but readings are missing).

explain=False stops at the first failed condition (cheapest; used for timing);
explain=True evaluates every condition so ALL reasons can be shown to the user.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from .explain import feature_label, fmt_value, val_label, var_label
from .rules import OPS, Cond, Rule

PROVED, REFUTED, UNKNOWN = "proved", "refuted", "unknown"


@dataclass
class ProofResult:
    goal: tuple
    status: str
    satisfied: list = field(default_factory=list)   # human-readable reasons that hold
    violated: list = field(default_factory=list)    # human-readable reasons that fail
    missing: list = field(default_factory=list)     # readings still needed to decide
    rules_tried: int = 0
    cond_evals: int = 0
    seconds: float = 0.0

    @property
    def proved(self) -> bool:
        return self.status == PROVED


def _describe(c: Cond, value, ok: bool) -> str:
    if not c.numeric:
        return f"{var_label(c.var)} is {val_label(c.val)}" if ok else f"{var_label(c.var)} is not {val_label(c.val)}"
    name, v, lim = feature_label(c.var), fmt_value(c.var, value), fmt_value(c.var, c.val)
    if c.op == ">=":
        return f"{name} = {v} (minimum {lim})" if ok else f"{name} = {v} is below the minimum {lim}"
    if c.op == "<=":
        return f"{name} = {v} (maximum {lim})" if ok else f"{name} = {v} is above the maximum {lim}"
    return f"{name} = {v} {'satisfies' if ok else 'fails'} the limit of {lim}"


def index_rules(rules: list[Rule]) -> dict:
    """{(variable, value): [rules that conclude it]}. Build once and pass as `index` to avoid re-indexing."""
    index: dict = {}
    for r in rules:
        index.setdefault((r.var, r.val), []).append(r)
    return index


def backward_chain(rules: list[Rule], goal: tuple, readings: dict, explain: bool = False,
                   index: dict | None = None) -> ProofResult:
    t0 = time.perf_counter()
    by_goal = index if index is not None else index_rules(rules)
    stats = {"tried": 0, "evals": 0}
    memo: dict = {}
    satisfied: list = []
    violated: list = []
    missing: list = []

    def eval_cond(c: Cond, stack: frozenset):
        """True / False / None (None = cannot tell yet)."""
        if c.numeric:
            value = readings.get(c.var)
            if value is None:
                if c.var not in missing:
                    missing.append(c.var)
                return None
            stats["evals"] += 1
            ok = OPS[c.op](value, c.val)
            (satisfied if ok else violated).append(_describe(c, value, ok))
            return ok
        stats["evals"] += 1
        sub = prove((c.var, c.val), stack)
        if sub == UNKNOWN:
            return None
        ok = sub == PROVED
        (satisfied if ok else violated).append(_describe(c, None, ok))
        return ok

    def prove(g: tuple, stack: frozenset) -> str:
        if g in memo:
            return memo[g]
        if g in stack:                       # cycle guard: a goal cannot depend on itself
            return REFUTED
        result = REFUTED                     # no rule concludes g -> cannot be derived
        for r in by_goal.get(g, []):
            stats["tried"] += 1
            any_false = any_none = False
            for c in r.conds:
                v = eval_cond(c, stack | {g})
                if v is False:
                    any_false = True
                    if not explain:
                        break
                elif v is None:
                    any_none = True
            outcome = REFUTED if any_false else UNKNOWN if any_none else PROVED
            if outcome == PROVED:
                result = PROVED
                break
            if outcome == UNKNOWN:
                result = UNKNOWN
        memo[g] = result
        return result

    status = prove(goal, frozenset())
    return ProofResult(goal, status, satisfied, violated, missing, stats["tried"], stats["evals"],
                       time.perf_counter() - t0)
