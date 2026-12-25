from src.baselines import run
from src.data import clean
from tests.synthetic import make_synthetic


def test_baselines_are_near_chance():
    df, _ = clean(make_synthetic(100))
    res = run(df, seeds=[1, 2])
    assert set(res["model"]) == {"majority_class", "stratified_random"}
    assert res["accuracy"].max() < 0.15          # 22 balanced classes -> about 4.5% chance
