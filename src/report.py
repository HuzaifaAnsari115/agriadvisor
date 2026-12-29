"""Merge every per-seed result file into one table for the README and the paper.

Run:  python -m src.report     ->  results/results_summary.csv and results/results_summary.md
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .config import RESULTS_DIR

FILES = ["baselines_per_seed.csv", "expert_per_seed.csv", "model_results_per_seed.csv", "hybrid_per_seed.csv"]
ORDER = ["majority_class", "stratified_random", "expert_system", "knn", "svm", "hybrid"]
NAMES = {"majority_class": "Majority class", "stratified_random": "Stratified random",
         "expert_system": "Expert system alone", "knn": "KNN", "svm": "SVM (RBF)", "hybrid": "Hybrid (SVM + rules)"}


def load_all(results_dir: Path) -> pd.DataFrame:
    frames = [pd.read_csv(Path(results_dir) / f)[["model", "seed", "accuracy", "macro_f1"]]
              for f in FILES if (Path(results_dir) / f).exists()]
    if not frames:
        raise FileNotFoundError("No result files found. Run baselines, expert_eval, models and hybrid_eval first.")
    return pd.concat(frames)


def build(results_dir: Path) -> pd.DataFrame:
    df = load_all(results_dir)
    g = df.groupby("model")[["accuracy", "macro_f1"]].agg(["mean", "std"])
    out = pd.DataFrame({
        "model": [NAMES.get(m, m) for m in g.index],
        "accuracy": [f"{g.loc[m, ('accuracy', 'mean')]:.4f} ± {g.loc[m, ('accuracy', 'std')]:.4f}" for m in g.index],
        "macro_f1": [f"{g.loc[m, ('macro_f1', 'mean')]:.4f} ± {g.loc[m, ('macro_f1', 'std')]:.4f}" for m in g.index],
        "seeds": [int(df[df.model == m].seed.nunique()) for m in g.index]}, index=g.index)
    return out.loc[[m for m in ORDER if m in out.index] + [m for m in out.index if m not in ORDER]].reset_index(drop=True)


def to_markdown(t: pd.DataFrame) -> str:
    lines = ["| " + " | ".join(t.columns) + " |", "|" + "---|" * len(t.columns)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in t.itertuples(index=False)]
    return "\n".join(lines)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(RESULTS_DIR))
    a = ap.parse_args(argv)
    t = build(Path(a.results))
    t.to_csv(Path(a.results) / "results_summary.csv", index=False)
    (Path(a.results) / "results_summary.md").write_text(to_markdown(t) + "\n")
    print(to_markdown(t))


if __name__ == "__main__":
    main()
