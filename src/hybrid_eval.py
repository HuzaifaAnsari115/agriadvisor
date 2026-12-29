"""Evaluate the hybrid advisor on the same 5 stratified splits as every other model.

Per seed:  tune SVM by CV on train -> choose the rule penalty by 5-fold CV on train (rules rebuilt inside each
fold, so nothing leaks) -> score the test split ONCE.   Run:  python -m src.hybrid_eval [--quick]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold

from .config import FEATURES, PROC_DIR, RESULTS_DIR, SEEDS, TARGET
from .data import split
from .hybrid import CONFIRMED, FLAGGED, HybridAdvisor, rank_candidates
from .models import MODELS_DIR, PARAM_GRIDS, QUICK_GRIDS, make_pipeline, tune_and_fit
from .rules import build_crop_rules, static_rules

PENALTIES = (1.0, 0.8, 0.6, 0.4, 0.2, 0.0)


def ml_top_batch(model, X: pd.DataFrame, k: int = 3) -> list:
    proba = model.predict_proba(X[FEATURES])
    order = np.argsort(-proba, axis=1)[:, :k]
    return [[(str(model.classes_[i]), float(p[i])) for i in o] for p, o in zip(proba, order)]


def choose_penalty(train: pd.DataFrame, params: dict, seed: int, penalties=PENALTIES, folds: int = 5):
    """Pick the penalty with the best out-of-fold accuracy (ties -> the larger, i.e. gentler, penalty value)."""
    oof = []
    for tr_i, va_i in StratifiedKFold(folds, shuffle=True, random_state=seed).split(train, train[TARGET]):
        tr, va = train.iloc[tr_i], train.iloc[va_i]
        model = make_pipeline("svm").set_params(**params, clf__probability=True, clf__random_state=seed)
        model.fit(tr[FEATURES], tr[TARGET])
        adv = HybridAdvisor(static_rules() + build_crop_rules(tr), model)
        for readings, label, ml in zip(va[FEATURES].to_dict("records"), va[TARGET], ml_top_batch(model, va)):
            oof.append((label, adv.judge(readings, ml)))
    table = pd.DataFrame([{"penalty": lam,
                           "cv_accuracy": float(np.mean([rank_candidates(list(c), lam)[0].crop == y for y, c in oof]))}
                          for lam in penalties])
    best = table.sort_values(["cv_accuracy", "penalty"], ascending=False).iloc[0]
    return float(best["penalty"]), table


def evaluate(df: pd.DataFrame, seeds=SEEDS, grid=None, results_dir=RESULTS_DIR, models_dir=MODELS_DIR,
             n_jobs: int = -1) -> pd.DataFrame:
    rows = []
    for seed in seeds:
        train, test = split(df, seed=seed)
        model, params, _ = tune_and_fit("svm", train, seed, grid or PARAM_GRIDS["svm"], n_jobs=n_jobs)
        lam, table = choose_penalty(train, params, seed)
        adv = HybridAdvisor(static_rules() + build_crop_rules(train), model, penalty=lam)

        y = test[TARGET].tolist()
        ml_pred, hy_pred, first_status = [], [], []
        for readings, ml in zip(test[FEATURES].to_dict("records"), ml_top_batch(model, test)):
            cands = adv.judge(readings, ml)
            first_status.append(cands[0].status)               # rules' verdict on the ML's own top-1
            ml_pred.append(ml[0][0])
            hy_pred.append(rank_candidates(list(cands), lam)[0].crop)
        ml_ok = np.array([a == b for a, b in zip(ml_pred, y)])
        hy_ok = np.array([a == b for a, b in zip(hy_pred, y)])
        st = np.array(first_status)
        conf, flag = st == CONFIRMED, st == FLAGGED
        rows.append({"model": "hybrid", "seed": seed,
                     "accuracy": accuracy_score(y, hy_pred),
                     "macro_f1": f1_score(y, hy_pred, average="macro", zero_division=0),
                     "ml_accuracy": float(ml_ok.mean()), "penalty": lam,
                     "fixed_by_rules": int((~ml_ok & hy_ok).sum()), "broken_by_rules": int((ml_ok & ~hy_ok).sum()),
                     "changed_rate": float(np.mean([a != b for a, b in zip(ml_pred, hy_pred)])),
                     "top1_confirmed_rate": float(conf.mean()), "top1_flagged_rate": float(flag.mean()),
                     "acc_when_confirmed": float(ml_ok[conf].mean()) if conf.any() else float("nan"),
                     "acc_when_flagged": float(ml_ok[flag].mean()) if flag.any() else float("nan")})
        if seed == seeds[0]:
            Path(models_dir).mkdir(parents=True, exist_ok=True)
            Path(results_dir).mkdir(parents=True, exist_ok=True)
            (Path(models_dir) / "hybrid_config.json").write_text(
                json.dumps({"base_model": "svm", "penalty": lam, "seed": seed}, indent=1))
            table.to_csv(Path(results_dir) / "hybrid_penalty_cv.csv", index=False)
    return pd.DataFrame(rows)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean", default=str(PROC_DIR / "clean.csv"))
    ap.add_argument("--results", default=str(RESULTS_DIR))
    ap.add_argument("--models", default=str(MODELS_DIR))
    ap.add_argument("--quick", action="store_true", help="small SVM grid")
    a = ap.parse_args(argv)
    res = evaluate(pd.read_csv(a.clean), grid=QUICK_GRIDS["svm"] if a.quick else None,
                   results_dir=a.results, models_dir=a.models)
    res.to_csv(Path(a.results) / "hybrid_per_seed.csv", index=False)
    pd.set_option("display.width", 200)
    print(res.drop(columns="model").round(4).to_string(index=False))
    print("\nmean:", res.drop(columns="model").mean().round(4).to_dict())


if __name__ == "__main__":
    main()
