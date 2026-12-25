# Rule base design (Member 1, 18-21 Dec)

## Working memory
- **Readings** (askable): N, P, K, temperature, humidity, ph, rainfall.
- **Facts** (derived): `(variable, value)` pairs. A variable may hold several values (e.g. several `advice`).

## Layers (a rule only uses facts from lower layers, so there are no cycles)
| Level | Purpose | Count | Example |
|---|---|---|---|
| 1 classify | number -> class | 23 | `temperature >= 30 -> temp_class = hot` |
| 2 composite | classes -> situation | 8 | `temp_class = hot AND humidity_class = humid -> climate = tropical_wet` |
| 3 crop | readings inside crop range -> `suitable = crop` | 22 | `N in [..] AND ... -> suitable = rice` (built from train data) |
| 4 advice | situation -> advice text | 11 | `n_class = low -> advice = "Add nitrogen..."` |

Total: 64 rules (requirement: at least 30).

## Goals
- **Forward chaining**: from the 7 readings derive all `suitable` crops and all `advice`.
- **Backward chaining**: goal `(suitable, X)`; find rule R3_X, ask for each missing reading, report which condition failed.

## Design decisions
- Level-3 ranges are the 1st-99th percentiles of each crop in the **training split only**, so the test set stays unseen.
- Level-1 bin edges are agronomic round numbers; check them against `results/figures/feature_by_crop.png` and adjust in `BINS`.
- Outliers are kept in the data: extreme values are real for some crops.
