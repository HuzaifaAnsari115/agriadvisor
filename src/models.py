"""KNN and SVM crop classifiers with grid search (Stage 2, Member 2).

Pipeline = StandardScaler (fitted on training data only) + classifier.
Hyper-parameters are chosen by 5-fold stratified cross-validation on the TRAINING split only.
The test split is scored exactly once per seed.

Run:  python -m src.models            (full grids, 5 seeds)
      python -m src.models --quick    (small grids, for a fast check)
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .config import FEATURES, FIG_DIR, PROC_DIR, RESULTS_DIR, ROOT, SEEDS, TARGET
from .data import split

MODELS_DIR = ROOT / "models"

PARAM_GRIDS = {
    "knn": {"clf__n_neighbors": [3, 5, 7, 9, 11, 15], "clf__weights": ["uniform", "distance"],
            "clf__metric": ["euclidean", "manhattan"]},
    "svm": {"clf__C": [0.1, 1, 10, 100], "clf__gamma": ["scale", 0.01, 0.1, 1]},
}
QUICK_GRIDS = {
    "knn": {"clf__n_neighbors": [3, 7], "clf__weights": ["distance"], "clf__metric": ["euclidean"]},
    "svm": {"clf__C": [10], "clf__gamma": ["scale"]},
}


def make_pipeline(name: str) -> Pipeline:
    clf = KNeighborsClassifier() if name == "knn" else SVC(kernel="rbf")
    return Pipeline([("scaler", StandardScaler()), ("clf", clf)])


def tune_and_fit(name: str, train: pd.DataFrame, seed: int, grid=None, cv: int = 5, n_jobs: int = -1):
    """Grid-search on the training split, then refit the best setting. Returns (model, best_params, cv_accuracy)."""
    X, y = train[FEATURES], train[TARGET]
    search = GridSearchCV(make_pipeline(name), grid or PARAM_GRIDS[name], scoring="accuracy",
                          cv=StratifiedKFold(cv, shuffle=True, random_state=seed), n_jobs=n_jobs, refit=False)
    search.fit(X, y)
    final = make_pipeline(name).set_params(**search.best_params_)
    if name == "svm":      # probabilities are needed by the app (top-3 with confidence)
        final.set_params(clf__probability=True, clf__random_state=seed)
    final.fit(X, y)
    return final, search.best_params_, float(search.best_score_)


def top_k(model, readings: dict, k: int = 3) -> list[tuple[str, float]]:
    proba = model.predict_proba(pd.DataFrame([readings])[FEATURES])[0]
    order = proba.argsort()[::-1][:k]
    return [(str(model.classes_[i]), float(proba[i])) for i in order]


def evaluate(df: pd.DataFrame, seeds=SEEDS, grids=None, models_dir=MODELS_DIR, results_dir=RESULTS_DIR,
             fig_dir=FIG_DIR, n_jobs: int = -1) -> pd.DataFrame:
    grids = grids or PARAM_GRIDS
    rows = []
    for seed in seeds:
        train, test = split(df, seed=seed)
        for name in ("knn", "svm"):
            t0 = time.perf_counter()
            model, best, cv_acc = tune_and_fit(name, train, seed, grids[name], n_jobs=n_jobs)
            fit_s = time.perf_counter() - t0
            pred = model.predict(test[FEATURES])            # test set scored once
            rows.append({"model": name, "seed": seed,
                         "accuracy": accuracy_score(test[TARGET], pred),
                         "macro_f1": f1_score(test[TARGET], pred, average="macro", zero_division=0),
                         "cv_accuracy": cv_acc, "best_params": json.dumps(best, default=str),
                         "tune_fit_seconds": round(fit_s, 2)})
            if seed == seeds[0]:                            # first seed: save model, report, figure
                Path(models_dir).mkdir(parents=True, exist_ok=True)
                joblib.dump(model, Path(models_dir) / f"{name}.joblib", compress=3)
                rep = pd.DataFrame(classification_report(test[TARGET], pred, output_dict=True, zero_division=0)).T
                rep.round(4).to_csv(Path(results_dir) / f"per_class_f1_{name}.csv")
                fig, ax = plt.subplots(figsize=(10, 9))
                ConfusionMatrixDisplay.from_predictions(test[TARGET], pred, ax=ax, xticks_rotation=60,
                                                        colorbar=False, cmap="Blues")
                ax.set_title(f"{name.upper()} confusion matrix (seed {seed})")
                fig.tight_layout(); Path(fig_dir).mkdir(parents=True, exist_ok=True)
                fig.savefig(Path(fig_dir) / f"confusion_matrix_{name}.png", dpi=200); plt.close(fig)
    return pd.DataFrame(rows)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean", default=str(PROC_DIR / "clean.csv"))
    ap.add_argument("--results", default=str(RESULTS_DIR))
    ap.add_argument("--models", default=str(MODELS_DIR))
    ap.add_argument("--figdir", default=str(FIG_DIR))
    ap.add_argument("--quick", action="store_true", help="small grids, for a fast check")
    a = ap.parse_args(argv)
    Path(a.results).mkdir(parents=True, exist_ok=True)
    res = evaluate(pd.read_csv(a.clean), grids=QUICK_GRIDS if a.quick else PARAM_GRIDS,
                   models_dir=a.models, results_dir=a.results, fig_dir=a.figdir)
    res.to_csv(Path(a.results) / "model_results_per_seed.csv", index=False)
    print(res.groupby("model")[["accuracy", "macro_f1", "cv_accuracy"]].agg(["mean", "std"]).round(4))
    print("best params, first seed:")
    print(res[res.seed == res.seed.min()][["model", "best_params"]].to_string(index=False))


if __name__ == "__main__":
    main()
