# AgriAdvisor: Expert System + Crop Recommendation ML

**Live demo:** _TODO (Streamlit Community Cloud link)_ | **Demo video:** _TODO_

![App screenshot](results/figures/app_screenshot.png) <!-- TODO add screenshot -->

AgriAdvisor recommends a crop from seven soil and weather readings (N, P, K, temperature,
humidity, pH, rainfall). KNN and SVM rank the crops; a forward/backward-chaining expert
system validates each suggestion and explains it with the rules that fired.

## Team
| Member | Student ID | Role |
|---|---|---|
| Huzaifa Ansari (Leader) | [20241-37264] | Expert system |
|  |  | ML models and evaluation |
|  |  | App, deployment, repo |

## Dataset
Crop Recommendation Dataset (A. Ingle), Kaggle: https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset
2,200 rows, 22 crops, 7 features. See `data/README.md` for download steps.

## Install and run locally
```bash
git clone <REPO_URL> && cd csc413-g00-agriadvisor
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# put Crop_recommendation.csv in data/raw/ first
python -m src.data          # clean + split
python -m src.eda           # figures in results/figures
python -m src.baselines     # baseline table in results/
python -m src.rules         # build rule base from the training split
pytest -q                   # unit tests
streamlit run app.py
```

## Results
_TODO: same numbers as the paper._

## Project structure
```
app.py            Streamlit entry point
src/              config, data, eda, baselines, rules (expert system), models (Day 22+)
tests/            unit tests
notebooks/        experiments
data/             README + sample only
results/          figures and tables
docs/             paper, slides, proposal, rule-base design
```

## References
_TODO_

## Licence
MIT, see `LICENSE`.
