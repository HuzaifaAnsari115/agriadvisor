"""Forward vs backward chaining on 50 test cases (Objective 1).

For each case, two goals are checked with backward chaining: the TRUE crop (usually provable) and a RANDOM OTHER
crop (usually refutable, so it can stop early). Forward chaining always derives everything.
Correctness check: backward 'proved' must equal 'crop is in the forward-chained suitable set' for every case.

Run:  python -m src.compare_chaining
"""
from __future__ import annotations

import argparse
import random
import time
from pathlib import Path

import pandas as pd

from .backward import PROVED, backward_chain, index_rules
from .config import FEATURES, PROC_DIR, RESULTS_DIR, SEED, TARGET
from .data import split
from .engine import forward_chain
from .rules import GOAL_VAR, build_crop_rules, static_rules


def _avg_ms(fn, reps: int) -> float:
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    return (time.perf_counter() - t0) / reps * 1000


def run(df: pd.DataFrame, seed: int = SEED, n_cases: int = 50, reps: int = 50) -> pd.DataFrame:
    train, test = split(df, seed=seed)
    crop_rules = build_crop_rules(train)
    rules = static_rules() + crop_rules
    crops = sorted(r.val for r in crop_rules)
    index = index_rules(rules)
    cases = test.sample(n_cases, random_state=seed)
    rng = random.Random(seed)
    rows = []
    for i, (readings, label) in enumerate(zip(cases[FEATURES].to_dict("records"), cases[TARGET])):
        other = rng.choice([c for c in crops if c != label])
        fw = forward_chain(rules, readings)
        suitable = set(fw.values(GOAL_VAR))
        fw_ms = _avg_ms(lambda: forward_chain(rules, readings), reps)
        for gtype, crop in (("true_crop", label), ("other_crop", other)):
            goal = (GOAL_VAR, crop)
            bw = backward_chain(rules, goal, readings, index=index)
            bw_ms = _avg_ms(lambda: backward_chain(rules, goal, readings, index=index), reps)
            rows.append({"case": i, "goal_type": gtype, "crop": crop, "backward_status": bw.status,
                         "agree": (bw.status == PROVED) == (crop in suitable),
                         "forward_rules_fired": len(fw.fired), "forward_rules_checked": fw.checks,
                         "forward_cond_evals": fw.cond_evals, "forward_ms": fw_ms,
                         "backward_rules_tried": bw.rules_tried, "backward_cond_evals": bw.cond_evals,
                         "backward_ms": bw_ms})
    return pd.DataFrame(rows)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean", default=str(PROC_DIR / "clean.csv"))
    ap.add_argument("--results", default=str(RESULTS_DIR))
    a = ap.parse_args(argv)
    res = run(pd.read_csv(a.clean))
    out = Path(a.results); out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / "chaining_comparison.csv", index=False)
    summary = res.groupby("goal_type")[[c for c in res.columns if c.startswith(("forward_", "backward_")) and c != "backward_status"]].mean().round(4)
    summary["agreement_rate"] = res.groupby("goal_type")["agree"].mean()
    summary.to_csv(out / "chaining_summary.csv")
    pd.set_option("display.width", 200)
    print(summary.T)


if __name__ == "__main__":
    main()
