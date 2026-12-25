"""Baselines on the same stratified splits as every other model, over 5 seeds.

Run:  python -m src.baselines
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, f1_score

from .config import FEATURES, PROC_DIR, RESULTS_DIR, SEEDS, TARGET
from .data import split

BASELINES = {"majority_class": "most_frequent", "stratified_random": "stratified"}


def run(df: pd.DataFrame, seeds=SEEDS) -> pd.DataFrame:
    rows = []
    for seed in seeds:
        train, test = split(df, seed=seed)
        for name, strategy in BASELINES.items():
            clf = DummyClassifier(strategy=strategy, random_state=seed)
            clf.fit(train[FEATURES], train[TARGET])
            pred = clf.predict(test[FEATURES])
            rows.append({"model": name, "seed": seed,
                         "accuracy": accuracy_score(test[TARGET], pred),
                         "macro_f1": f1_score(test[TARGET], pred, average="macro", zero_division=0)})
    return pd.DataFrame(rows)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean", default=str(PROC_DIR / "clean.csv"))
    ap.add_argument("--results", default=str(RESULTS_DIR))
    a = ap.parse_args(argv)
    per_seed = run(pd.read_csv(a.clean))
    summary = per_seed.groupby("model")[["accuracy", "macro_f1"]].agg(["mean", "std"]).round(4)
    res = Path(a.results); res.mkdir(parents=True, exist_ok=True)
    per_seed.to_csv(res / "baselines_per_seed.csv", index=False)
    summary.to_csv(res / "baselines_summary.csv")
    print(summary)


if __name__ == "__main__":
    main()
