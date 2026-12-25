"""Load, clean and split the crop dataset.

Run:  python -m src.data [--raw PATH] [--outdir DIR] [--results DIR]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from .config import (FEATURES, PHYSICAL_RANGES, PROC_DIR, RAW_FILE, RESULTS_DIR,
                     SAMPLE_FILE, SEED, TARGET, TEST_SIZE)

ALIASES = {
    "n": "N", "nitrogen": "N", "p": "P", "phosphorus": "P", "phosphorous": "P",
    "k": "K", "potassium": "K", "temperature": "temperature", "temp": "temperature",
    "humidity": "humidity", "ph": "ph", "rainfall": "rainfall", "rain": "rainfall",
    "label": "label", "crop": "label",
}


def load_raw(path: Path = RAW_FILE) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Download Crop_recommendation.csv from Kaggle (see data/README.md).")
    return pd.read_csv(path)


def standardise_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.rename(columns=lambda c: ALIASES.get(str(c).strip().lower(), str(c).strip()))
    missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns after renaming: {missing}. Found: {list(df.columns)}")
    return df[FEATURES + [TARGET]].copy()


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Return (clean_df, report). Steps are logged so the paper can quote them."""
    report: dict = {"rows_in": int(len(df))}
    df = standardise_columns(df)

    df[TARGET] = df[TARGET].astype(str).str.strip().str.lower()
    for f in FEATURES:
        df[f] = pd.to_numeric(df[f], errors="coerce")

    before = len(df)
    df = df.replace({TARGET: {"": pd.NA, "nan": pd.NA}}).dropna()
    report["dropped_missing"] = int(before - len(df))

    before = len(df)
    df = df.drop_duplicates()
    report["dropped_duplicates"] = int(before - len(df))

    before = len(df)
    ok = pd.Series(True, index=df.index)
    for f, (lo, hi) in PHYSICAL_RANGES.items():
        ok &= df[f].between(lo, hi)
    df = df[ok]
    report["dropped_impossible_values"] = int(before - len(df))

    # Outliers are reported but KEPT: extreme values are real for some crops
    # (e.g. rice rainfall, grapes/apple potassium).
    outliers = {}
    for f in FEATURES:
        q1, q3 = df[f].quantile([0.25, 0.75])
        iqr = q3 - q1
        outliers[f] = int(((df[f] < q1 - 1.5 * iqr) | (df[f] > q3 + 1.5 * iqr)).sum())
    report["iqr_outliers_kept"] = outliers

    df = df.reset_index(drop=True)
    counts = df[TARGET].value_counts()
    report.update(rows_out=int(len(df)), n_classes=int(counts.size),
                  min_class_count=int(counts.min()), max_class_count=int(counts.max()),
                  class_counts={k: int(v) for k, v in counts.sort_index().items()})
    return df, report


def split(df: pd.DataFrame, seed: int = SEED, test_size: float = TEST_SIZE):
    """Stratified train/test split. The test set is used once, at the end."""
    return train_test_split(df, test_size=test_size, stratify=df[TARGET],
                            random_state=seed)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(RAW_FILE))
    ap.add_argument("--outdir", default=str(PROC_DIR))
    ap.add_argument("--results", default=str(RESULTS_DIR))
    ap.add_argument("--sample", default=str(SAMPLE_FILE))
    a = ap.parse_args(argv)

    df, report = clean(load_raw(a.raw))
    train, test = split(df)
    out = Path(a.outdir); out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "clean.csv", index=False)
    train.to_csv(out / "train.csv", index=False)
    test.to_csv(out / "test.csv", index=False)
    sample = df.groupby(TARGET, group_keys=False).head(5)
    Path(a.sample).parent.mkdir(parents=True, exist_ok=True)
    sample.to_csv(a.sample, index=False)

    report.update(seed=SEED, test_size=TEST_SIZE, n_train=int(len(train)), n_test=int(len(test)))
    res = Path(a.results); res.mkdir(parents=True, exist_ok=True)
    (res / "data_cleaning_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "class_counts"}, indent=2))


if __name__ == "__main__":
    main()
