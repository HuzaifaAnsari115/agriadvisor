"""Forward-chaining inference engine (Stage 2, Member 1).

Data-driven: start from the 7 readings, keep firing every rule whose conditions hold,
add its conclusion to working memory, and repeat until no new rule can fire (a fixpoint).

Also provides the expert system's own crop prediction, used as the "expert system alone" baseline:
 - rules say WHICH crops are suitable (all 7 readings inside the crop's range);
 - if several are suitable, the one whose ranges are centred closest to the readings wins;
 - if none is suitable, the closest crop overall is returned and the answer is flagged as "no rule matched".
"""
from __future__ import annotations

import time
from dataclasses import dataclass

from .config import FEATURES
from .rules import GOAL_VAR, Rule, holds


@dataclass
class ChainResult:
    facts: set          # all (variable, value) pairs derived
    fired: list         # rules, in the order they fired
    cycles: int         # passes over the rule list until nothing new fired
    checks: int         # rules tested (a cost measure for the forward-vs-backward comparison)
    seconds: float      # wall-clock inference time
    cond_evals: int = 0 # individual conditions evaluated

    def values(self, var: str) -> list:
        return sorted(v for k, v in self.facts if k == var)

    def trace(self) -> list[str]:
        return [f"{i}. {r.id}: {r.text()}" for i, r in enumerate(self.fired, 1)]


def forward_chain(rules: list[Rule], readings: dict) -> ChainResult:
    t0 = time.perf_counter()
    facts: set = set()
    fired: list[Rule] = []
    pending = list(rules)
    cycles = checks = evals = 0
    progress = True
    while progress:
        progress = False
        cycles += 1
        still = []
        for r in pending:
            checks += 1
            ok = True
            for c in r.conds:
                evals += 1
                if not holds(c, readings, facts):
                    ok = False
                    break
            if ok:
                facts.add((r.var, r.val))
                fired.append(r)
                progress = True
            else:
                still.append(r)
        pending = still
    return ChainResult(facts, fired, cycles, checks, time.perf_counter() - t0, evals)


# ------------------------------------------------------------------ expert-system prediction
def crop_ranges(rules: list[Rule]) -> dict:
    """{crop: {feature: (lo, hi)}} read back from the level-3 crop rules."""
    out: dict = {}
    for r in rules:
        if r.var != GOAL_VAR:
            continue
        rng: dict = {}
        for c in r.conds:
            lo, hi = rng.get(c.var, (None, None))
            rng[c.var] = (c.val, hi) if c.op == ">=" else (lo, c.val)
        out[r.val] = rng
    return out


def fit_score(ranges: dict, readings: dict) -> float:
    """Mean normalised distance from the centre of the crop's ranges (0 = dead centre, 1 = on the edge)."""
    total = 0.0
    for f in FEATURES:
        lo, hi = ranges[f]
        half = max((hi - lo) / 2, 0.5)
        total += abs(readings[f] - (lo + hi) / 2) / half
    return total / len(FEATURES)


def predict_expert(ranges: dict, suitable: list, readings: dict) -> tuple[str, bool]:
    """Return (crop, rule_matched). Ties among suitable crops, or no suitable crop, fall back to fit_score."""
    pool = suitable if suitable else list(ranges)
    best = min(pool, key=lambda c: fit_score(ranges[c], readings))
    return best, bool(suitable)
