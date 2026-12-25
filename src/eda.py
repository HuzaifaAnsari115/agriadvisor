"""Exploratory data analysis figures -> results/figures.  Run: python -m src.eda"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from .config import FEATURES, FIG_DIR, PROC_DIR, TARGET


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean", default=str(PROC_DIR / "clean.csv"))
    ap.add_argument("--figdir", default=str(FIG_DIR))
    a = ap.parse_args(argv)
    df = pd.read_csv(a.clean)
    fig_dir = Path(a.figdir); fig_dir.mkdir(parents=True, exist_ok=True)

    df.describe().T.round(2).to_csv(fig_dir.parent / "eda_summary_stats.csv")

    plt.figure(figsize=(9, 4))
    df[TARGET].value_counts().sort_index().plot.bar(color="#2e75b6")
    plt.ylabel("rows"); plt.title("Class balance"); plt.tight_layout()
    plt.savefig(fig_dir / "class_balance.png", dpi=200); plt.close()

    plt.figure(figsize=(6, 5))
    sns.heatmap(df[FEATURES].corr(), annot=True, fmt=".2f", cmap="vlag", center=0)
    plt.title("Feature correlation"); plt.tight_layout()
    plt.savefig(fig_dir / "correlation.png", dpi=200); plt.close()

    order = df.groupby(TARGET)["temperature"].median().sort_values().index
    fig, axes = plt.subplots(len(FEATURES), 1, figsize=(10, 2.4 * len(FEATURES)), sharex=True)
    for ax, f in zip(axes, FEATURES):
        sns.boxplot(data=df, x=TARGET, y=f, order=order, ax=ax, color="#9dc3e6", fliersize=2)
        ax.set_xlabel("")
    plt.xticks(rotation=60, ha="right"); plt.tight_layout()
    plt.savefig(fig_dir / "feature_by_crop.png", dpi=200); plt.close()
    print(f"Figures written to {fig_dir}")


if __name__ == "__main__":
    main()
