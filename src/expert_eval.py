"""Evaluate the expert system alone on the same 5 stratified splits as every other model.

For each seed the crop rules are rebuilt from THAT seed's training split, so the test rows are never seen.
Run:  python -m src.expert_eval
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from .config import FEATURES, PROC_DIR, RESULTS_DIR, SEEDS, TARGET
from .data import split
from .engine import crop_ranges, forward_chain, predict_expert
from .rules import GOAL_VAR, build_crop_rules, static_rules


def evaluate(df: pd.DataFrame, seeds=SEEDS) -> pd.DataFrame:
    rows = []
    for seed in seeds:
        train, test = split(df, seed=seed)
        crop_rules = build_crop_rules(train)
        rules = static_rules() + crop_rules
        ranges = crop_ranges(crop_rules)
        preds, n_suit, n_fired, ms = [], [], [], []
        for readings in test[FEATURES].to_dict("records"):
            res = forward_chain(rules, readings)
            suitable = res.values(GOAL_VAR)
            preds.append(predict_expert(ranges, suitable, readings)[0])
            n_suit.append(len(suitable)); n_fired.append(len(res.fired)); ms.append(res.seconds * 1000)
        n_suit = pd.Series(n_suit)
        rows.append({"model": "expert_system", "seed": seed,
                     "accuracy": accuracy_score(test[TARGET], preds),
                     "macro_f1": f1_score(test[TARGET], preds, average="macro", zero_division=0),
                     "no_rule_matched": float((n_suit == 0).mean()),
                     "several_rules_matched": float((n_suit > 1).mean()),
                     "mean_rules_fired": sum(n_fired) / len(n_fired),
                     "mean_inference_ms": sum(ms) / len(ms)})
    return pd.DataFrame(rows)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean", default=str(PROC_DIR / "clean.csv"))
    ap.add_argument("--results", default=str(RESULTS_DIR))
    a = ap.parse_args(argv)
    res = evaluate(pd.read_csv(a.clean))
    out = Path(a.results); out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / "expert_per_seed.csv", index=False)
    print(res.drop(columns="model").describe().loc[["mean", "std"]].round(4).T)


if __name__ == "__main__":
    main()
