"""Hybrid advisor (Stage 3): ML ranks the top-k crops, the rules confirm or flag each one.

 1. SVM gives the top-k crops with probabilities.
 2. For every candidate the backward chainer tries to prove (suitable, crop):
       PROVED  -> "confirmed"     all readings are inside the crop's known range
       REFUTED -> "flagged"       at least one reading is outside it (reasons are listed)
       UNKNOWN -> "undetermined"  some readings are missing
 3. score = ML probability, multiplied by `penalty` when flagged. Candidates are re-ranked by score.
    penalty = 1.0 means "rules only explain"; smaller values let the rules demote flagged crops.
    The value is chosen by cross-validation on the training split (src/hybrid_eval.py).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from .backward import PROVED, REFUTED, backward_chain, index_rules
from .engine import forward_chain
from .models import top_k
from .rules import GOAL_VAR, Rule

CONFIRMED, FLAGGED, UNDETERMINED = "confirmed", "flagged", "undetermined"


@dataclass
class Candidate:
    crop: str
    ml_prob: float
    status: str
    satisfied: list = field(default_factory=list)
    violated: list = field(default_factory=list)
    missing: list = field(default_factory=list)
    score: float = 0.0


@dataclass
class HybridResult:
    candidates: list            # re-ranked, best first
    ml_top1: str                # what the ML model alone would answer
    also_consider: list         # crops the rules accept that the ML top-k did not contain
    seconds: float

    @property
    def top(self) -> Candidate:
        return self.candidates[0]

    @property
    def changed(self) -> bool:
        return self.top.crop != self.ml_top1


def rank_candidates(cands: list, penalty: float) -> list:
    for c in cands:
        c.score = c.ml_prob * (penalty if c.status == FLAGGED else 1.0)
    return sorted(cands, key=lambda c: (-c.score, -c.ml_prob))


class HybridAdvisor:
    def __init__(self, rules: list[Rule], model, penalty: float = 0.5, k: int = 3):
        self.rules, self.model, self.penalty, self.k = rules, model, penalty, k
        self.index = index_rules(rules)

    def judge(self, readings: dict, ml_top: list) -> list:
        """Rules-only step: attach a status and reasons to each (crop, probability) from the ML model."""
        out = []
        for crop, p in ml_top:
            pr = backward_chain(self.rules, (GOAL_VAR, crop), readings, explain=True, index=self.index)
            status = CONFIRMED if pr.status == PROVED else FLAGGED if pr.status == REFUTED else UNDETERMINED
            out.append(Candidate(crop, p, status, pr.satisfied, pr.violated, pr.missing))
        return out

    def recommend(self, readings: dict) -> HybridResult:
        t0 = time.perf_counter()
        ml = top_k(self.model, readings, self.k)
        cands = self.judge(readings, ml)
        ranked = rank_candidates(list(cands), self.penalty)
        accepted = forward_chain(self.rules, readings).values(GOAL_VAR)
        extra = [c for c in accepted if c not in {x for x, _ in ml}]
        return HybridResult(ranked, ml[0][0], extra, time.perf_counter() - t0)
