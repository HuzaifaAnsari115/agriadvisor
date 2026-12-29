"""Figures for the paper -> results/figures.  Run: python -m src.figures
Each figure is built only if its input file exists."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .config import FIG_DIR, RESULTS_DIR
from .report import NAMES, ORDER, load_all

GREY, BLUE, ORANGE = "#9aa5b1", "#2e75b6", "#d9822b"


def _clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def model_comparison(res: Path, fig: Path) -> None:
    g = load_all(res).groupby("model")["accuracy"].agg(["mean", "std"])
    models = [m for m in ORDER if m in g.index]
    colors = [GREY if m in ("majority_class", "stratified_random") else ORANGE if m == "hybrid" else BLUE for m in models]
    fig_, ax = plt.subplots(figsize=(7, 3.6))
    y = range(len(models))
    ax.barh(list(y), [g.loc[m, "mean"] for m in models], xerr=[g.loc[m, "std"] for m in models], color=colors, capsize=3)
    for i, m in enumerate(models):
        ax.text(g.loc[m, "mean"] + 0.012, i, f"{g.loc[m, 'mean']:.3f}", va="center", fontsize=9)
    ax.set_yticks(list(y)); ax.set_yticklabels([NAMES[m] for m in models]); ax.invert_yaxis()
    ax.set_xlim(0, 1.1); ax.set_xlabel("Test accuracy (mean ± std, 5 seeds)"); _clean(ax)
    fig_.tight_layout(); fig_.savefig(fig / "model_comparison.png", dpi=200); plt.close(fig_)


def chaining(res: Path, fig: Path) -> None:
    f = res / "chaining_summary.csv"
    if not f.exists():
        return
    s = pd.read_csv(f, index_col=0)
    fig_, axes = plt.subplots(1, 2, figsize=(8, 3.4))
    for ax, (fw, bw, title) in zip(axes, [("forward_cond_evals", "backward_cond_evals", "Conditions evaluated"),
                                          ("forward_ms", "backward_ms", "Inference time (ms)")]):
        x = range(len(s))
        ax.bar([i - 0.2 for i in x], s[fw], 0.4, label="Forward", color=BLUE)
        ax.bar([i + 0.2 for i in x], s[bw], 0.4, label="Backward", color=ORANGE)
        ax.set_xticks(list(x)); ax.set_xticklabels([i.replace("_", " ") for i in s.index]); ax.set_title(title); _clean(ax)
    h, l = axes[0].get_legend_handles_labels()
    fig_.legend(h, l, loc="lower center", ncol=2, frameon=False)
    fig_.tight_layout(rect=(0, 0.08, 1, 1)); fig_.savefig(fig / "chaining_comparison.png", dpi=200); plt.close(fig_)


def hybrid_agreement(res: Path, fig: Path) -> None:
    f = res / "hybrid_per_seed.csv"
    if not f.exists():
        return
    h = pd.read_csv(f)
    vals = [h["acc_when_confirmed"].mean(), h["acc_when_flagged"].mean()]
    share = [h["top1_confirmed_rate"].mean(), h["top1_flagged_rate"].mean()]
    fig_, ax = plt.subplots(figsize=(5, 3.4))
    ax.bar(["Rules confirm\nML top-1", "Rules flag\nML top-1"], vals, color=[BLUE, ORANGE])
    for i, (v, s) in enumerate(zip(vals, share)):
        if v == v:
            ax.text(i, v + 0.02, f"{v:.1%}\n({s:.1%} of cases)", ha="center", fontsize=9)
    ax.set_ylim(0, 1.2); ax.set_ylabel("ML top-1 accuracy"); _clean(ax)
    fig_.tight_layout(); fig_.savefig(fig / "hybrid_agreement.png", dpi=200); plt.close(fig_)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(RESULTS_DIR))
    ap.add_argument("--figdir", default=str(FIG_DIR))
    a = ap.parse_args(argv)
    res, fig = Path(a.results), Path(a.figdir)
    fig.mkdir(parents=True, exist_ok=True)
    model_comparison(res, fig); chaining(res, fig); hybrid_agreement(res, fig)
    print("figures written to", fig)


if __name__ == "__main__":
    main()
