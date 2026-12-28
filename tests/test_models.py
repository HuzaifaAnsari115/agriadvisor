import joblib
import pytest

from src.config import FEATURES, TARGET
from src.data import clean, split
from src.models import make_pipeline, top_k, tune_and_fit
from src.report import build, to_markdown
from tests.synthetic import make_synthetic

SMALL = {"knn": {"clf__n_neighbors": [3, 7], "clf__weights": ["distance"], "clf__metric": ["euclidean"]},
         "svm": {"clf__C": [10], "clf__gamma": ["scale"]}}


@pytest.fixture(scope="module")
def data():
    df, _ = clean(make_synthetic(60))
    return split(df, seed=42)


@pytest.mark.parametrize("name", ["knn", "svm"])
def test_tune_fit_and_score(name, data):
    train, test = data
    model, best, cv_acc = tune_and_fit(name, train, seed=42, grid=SMALL[name], cv=3, n_jobs=1)
    assert cv_acc > 0.85 and set(best) <= set(SMALL[name])
    assert (model.predict(test[FEATURES]) == test[TARGET]).mean() > 0.85


def test_top_k_and_roundtrip(data, tmp_path):
    train, test = data
    model, _, _ = tune_and_fit("svm", train, seed=42, grid=SMALL["svm"], cv=3, n_jobs=1)
    joblib.dump(model, tmp_path / "m.joblib")
    loaded = joblib.load(tmp_path / "m.joblib")
    res = top_k(loaded, test[FEATURES].iloc[0].to_dict(), k=3)
    assert len(res) == 3 and res[0][1] >= res[1][1] >= res[2][1]
    assert all(0 <= p <= 1 for _, p in res) and res[0][0] == test[TARGET].iloc[0]


def test_scaler_is_inside_pipeline():
    assert [n for n, _ in make_pipeline("knn").steps] == ["scaler", "clf"]


def test_report_merges_files(tmp_path):
    import pandas as pd
    base = pd.DataFrame({"model": ["majority_class"] * 2, "seed": [1, 2], "accuracy": [.04, .05], "macro_f1": [0, 0]})
    mod = pd.DataFrame({"model": ["knn"] * 2, "seed": [1, 2], "accuracy": [.97, .98], "macro_f1": [.97, .98]})
    base.to_csv(tmp_path / "baselines_per_seed.csv", index=False)
    mod.to_csv(tmp_path / "model_results_per_seed.csv", index=False)
    t = build(tmp_path)
    assert list(t["model"]) == ["Majority class", "KNN"] and "±" in t.loc[1, "accuracy"]
    assert to_markdown(t).startswith("| model |")
