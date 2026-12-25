import numpy as np
import pandas as pd
import pytest

from src.config import FEATURES, TARGET
from src.data import clean, split, standardise_columns
from tests.synthetic import make_synthetic


def test_clean_removes_bad_rows_and_normalises_labels():
    df = make_synthetic(10).astype({"N": float})
    bad = df.iloc[:1].copy(); bad.loc[:, "ph"] = 25            # impossible pH
    nan = df.iloc[1:2].copy(); nan.loc[:, "N"] = np.nan
    dup = df.iloc[2:3].copy()
    messy = pd.concat([df, bad, nan, dup], ignore_index=True)
    messy.loc[3, TARGET] = "  RICE "
    out, rep = clean(messy)
    assert rep["dropped_missing"] == 1
    assert rep["dropped_duplicates"] == 1
    assert rep["dropped_impossible_values"] == 1
    assert out[TARGET].str.strip().eq(out[TARGET]).all() and out[TARGET].str.islower().all()
    assert len(out) == rep["rows_out"] == len(df)


def test_alias_columns_are_renamed():
    df = make_synthetic(2).rename(columns={"N": "Nitrogen", "label": "Crop"})
    assert list(standardise_columns(df).columns) == FEATURES + [TARGET]


def test_missing_column_raises():
    with pytest.raises(ValueError):
        standardise_columns(make_synthetic(2).drop(columns=["ph"]))


def test_split_is_stratified_disjoint_and_reproducible():
    df, _ = clean(make_synthetic(50))
    a_tr, a_te = split(df, seed=1)
    b_tr, b_te = split(df, seed=1)
    assert a_te.index.equals(b_te.index)
    assert set(a_tr.index).isdisjoint(a_te.index)
    assert len(a_tr) + len(a_te) == len(df)
    assert a_te[TARGET].value_counts().nunique() == 1          # perfectly balanced, 22 classes
