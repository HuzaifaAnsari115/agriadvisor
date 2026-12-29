# AgriAdvisor: Expert System + Crop Recommendation ML

**Live demo:** _TODO (Streamlit Community Cloud link)_ | **Demo video:** _TODO_

![App screenshot](results/figures/app_screenshot.png) <!-- TODO add screenshot -->

AgriAdvisor recommends a crop from seven soil and weather readings (N, P, K, temperature,
humidity, pH, rainfall). KNN and SVM rank the crops; a forward/backward-chaining expert
system validates each suggestion and explains it with the rules that fired.

## Team
| Member | Student ID | Role |
|---|---|---|
| [Name 1] (Leader) | [ID] | Expert system |
| [Name 2] | [ID] | ML models and evaluation |
| [Name 3] | [ID] | App, deployment, repo |

## Dataset
Crop Recommendation Dataset (A. Ingle), Kaggle: https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset
2,200 rows, 22 crops (100 each), 7 features (N, P, K, temperature, humidity, pH, rainfall).
Download `Crop_recommendation.csv` into `data/raw/` (see `data/README.md`). No missing values or duplicates were found;
outliers are kept because extreme values are real for some crops.

## Install and run locally
```bash
git clone <REPO_URL> && cd agriadvisor
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m src.data          # clean + stratified 80/20 split (seed 42)
python -m src.eda           # figures in results/figures
python -m src.baselines     # majority and random baselines, 5 seeds
python -m src.rules         # build the 64-rule base from the training split
python -m src.expert_eval   # expert system alone, 5 seeds
python -m src.models        # KNN and SVM grid search, 5 seeds, saves models/
python -m src.hybrid_eval   # hybrid (SVM + rules) over 5 seeds, saves models/hybrid_config.json
python -m src.compare_chaining  # forward vs backward chaining on 50 test cases
python -m src.report        # merges everything into results/results_summary.md
python -m src.figures       # figures for the paper
pytest -q                   # unit tests
streamlit run app.py
```
All experiments use 5 fixed seeds (42-46). Hyper-parameters are tuned by 5-fold cross-validation on the training
split only; the test split is scored once per seed.

## Method
1. **Rule base** (`src/rules.py`): 23 classification rules, 8 composite rules, 22 crop rules (value ranges taken from the
   training split) and 11 advice rules. See `docs/rule_base_design.md`.
2. **Forward chaining** (`src/engine.py`): fires rules until no new fact appears and records the rule trace.
3. **Backward chaining** (`src/backward.py`): proves "crop X is suitable", lists every reason, and names the readings it
   still needs when some are missing.
4. **ML** (`src/models.py`): StandardScaler + KNN or RBF-SVM, tuned with grid search.
5. **Hybrid** (`src/hybrid.py`): the SVM ranks the top-3 crops, the rules confirm or flag each one, and flagged crops are
   demoted by a penalty chosen by cross-validation on the training split (`src/hybrid_eval.py`).

## Results
Mean ± std over 5 seeds on the held-out test split (copy the table printed by `python -m src.report`):

_TODO paste results/results_summary.md here; numbers must match the paper._

## Project structure
```
app.py            Streamlit entry point
src/              config, data, eda, baselines, rules, engine, backward, hybrid, expert_eval, models,
                  hybrid_eval, compare_chaining, report, figures
tests/            unit tests
notebooks/        experiments
data/             README + sample only
models/           trained KNN and SVM (small)
results/          figures and tables
docs/             paper, slides, proposal, rule-base design
```

## AI-usage statement
_TODO: list the tools used, for what, and how the output was checked (required by the course)._

## References
_TODO_

## Licence
MIT, see `LICENSE`.
