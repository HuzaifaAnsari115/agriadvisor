# Data
Full dataset is **not** committed. Download `Crop_recommendation.csv` from
https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset
and place it in `data/raw/`. Then run `python -m src.data`, which writes
`data/processed/{clean,train,test}.csv` (ignored by git) and `data/sample.csv` (committed, 5 rows per crop).
