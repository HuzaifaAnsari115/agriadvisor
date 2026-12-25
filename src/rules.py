"""Rule base for AgriAdvisor: facts, goals, rules, builder and validator.

WORKING MEMORY
  readings : dict  feature -> number          (the 7 askable inputs)
  facts    : set   of (variable, value) pairs (symbolic, may hold several values per variable)

RULE LEVELS (a rule may only use facts produced at a lower level)
  1  classify   numeric reading -> class       temperature >= 30 THEN temp_class = hot
  2  composite  classes -> situation           temp_class=hot AND humidity_class=humid THEN climate = tropical_wet
  3  crop       readings in crop's range       N in [..] AND P in [..] ... THEN suitable = rice   (built from TRAIN data)
  4  advice     classes/situations -> advice   n_class = low THEN advice = "Add nitrogen..."

GOALS
  forward  : derive every (suitable, crop) and every (advice, text)
  backward : prove (suitable, X) for a chosen crop X, asking only for missing readings

Run:  python -m src.rules [--train PATH] [--out PATH]   (builds + validates + reports coverage)
"""
from __future__ import annotations

import argparse
import json
import math
import operator
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .config import CROP_RULES_FILE, FEATURES, PROC_DIR, RESULTS_DIR, TARGET

OPS = {"<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge, "==": operator.eq}
GOAL_VAR, ADVICE_VAR = "suitable", "advice"
ASKABLE = tuple(FEATURES)
LEVEL_NAMES = {1: "classify", 2: "composite", 3: "crop", 4: "advice"}


@dataclass(frozen=True)
class Cond:
    var: str
    op: str
    val: object

    @property
    def numeric(self) -> bool:
        return self.var in FEATURES

    def text(self) -> str:
        return f"{self.var} is {self.val}" if self.op == "==" else f"{self.var} {self.op} {self.val}"


@dataclass(frozen=True)
class Rule:
    id: str
    level: int
    conds: tuple
    var: str
    val: str
    why: str = ""

    def text(self) -> str:
        return f"IF {' AND '.join(c.text() for c in self.conds)} THEN {self.var} = {self.val}"

    def to_dict(self) -> dict:
        return {"id": self.id, "level": self.level, "var": self.var, "val": self.val, "why": self.why,
                "conds": [{"var": c.var, "op": c.op, "val": c.val} for c in self.conds]}

    @staticmethod
    def from_dict(d: dict) -> "Rule":
        return Rule(d["id"], d["level"], tuple(Cond(**c) for c in d["conds"]), d["var"], d["val"], d.get("why", ""))


# ---------------------------------------------------------------- level 1: classification
# (label, lower bound inclusive, upper bound exclusive); None = open. Check against EDA.
BINS = {
    "N": ("n_class", [("low", None, 40), ("medium", 40, 80), ("high", 80, None)]),
    "P": ("p_class", [("low", None, 35), ("medium", 35, 100), ("high", 100, None)]),
    "K": ("k_class", [("low", None, 35), ("medium", 35, 100), ("high", 100, None)]),
    "temperature": ("temp_class", [("cool", None, 20), ("mild", 20, 26), ("warm", 26, 30), ("hot", 30, None)]),
    "humidity": ("humidity_class", [("dry", None, 40), ("moderate", 40, 75), ("humid", 75, None)]),
    "ph": ("ph_class", [("acidic", None, 6.0), ("neutral", 6.0, 7.0), ("alkaline", 7.0, None)]),
    "rainfall": ("rain_class", [("low", None, 70), ("moderate", 70, 130), ("high", 130, 200), ("very_high", 200, None)]),
}


def classify_rules() -> list[Rule]:
    rules = []
    for feat, (cvar, bins) in BINS.items():
        for label, lo, hi in bins:
            conds = []
            if lo is not None:
                conds.append(Cond(feat, ">=", lo))
            if hi is not None:
                conds.append(Cond(feat, "<", hi))
            rules.append(Rule(f"R1_{feat}_{label}", 1, tuple(conds), cvar, label,
                              f"{feat} falls in the '{label}' band"))
    return rules


# ---------------------------------------------------------------- level 2: composite situations
def _c(*pairs):
    return tuple(Cond(v, "==", x) for v, x in pairs)


COMPOSITE = [
    ("R2_tropical_wet_warm", _c(("temp_class", "warm"), ("humidity_class", "humid")), "climate", "tropical_wet", "Warm and humid air"),
    ("R2_tropical_wet_hot", _c(("temp_class", "hot"), ("humidity_class", "humid")), "climate", "tropical_wet", "Hot and humid air"),
    ("R2_temperate_humid", _c(("temp_class", "mild"), ("humidity_class", "humid")), "climate", "temperate_humid", "Mild and humid air"),
    ("R2_dry_air", _c(("humidity_class", "dry")), "climate", "dry", "Dry air"),
    ("R2_water_abundant", _c(("rain_class", "very_high")), "water", "abundant", "Very high rainfall"),
    ("R2_water_scarce", _c(("rain_class", "low")), "water", "scarce", "Low rainfall"),
    ("R2_orchard_nutrients", _c(("p_class", "high"), ("k_class", "high")), "nutrients", "orchard_type", "High P and K, typical of orchard crops"),
    ("R2_nitrogen_rich", _c(("n_class", "high")), "nutrients", "nitrogen_rich", "High nitrogen"),
]

# ---------------------------------------------------------------- level 4: advice
ADVICE = [
    ("R4_add_nitrogen", _c(("n_class", "low")), "Soil nitrogen is low: add urea or compost, or rotate with a legume."),
    ("R4_add_phosphorus", _c(("p_class", "low")), "Soil phosphorus is low: add DAP or single super phosphate."),
    ("R4_add_potassium", _c(("k_class", "low")), "Soil potassium is low: add muriate of potash or wood ash."),
    ("R4_lime", _c(("ph_class", "acidic")), "Soil is acidic: apply agricultural lime to raise pH."),
    ("R4_acidify", _c(("ph_class", "alkaline")), "Soil is alkaline: add gypsum, sulfur or organic matter to lower pH."),
    ("R4_irrigate", _c(("water", "scarce")), "Rainfall is low: plan irrigation or choose drought-tolerant varieties."),
    ("R4_drainage", _c(("water", "abundant")), "Rainfall is very high: use raised beds and drainage to avoid waterlogging."),
    ("R4_mulch", _c(("climate", "dry")), "Air is dry: mulch to hold soil moisture."),
    ("R4_heat", _c(("temp_class", "hot")), "Temperature is high: use heat-tolerant varieties and irrigate early in the day."),
    ("R4_frost", _c(("temp_class", "cool")), "Temperature is low: protect seedlings from frost and sow later."),
    ("R4_fungal", _c(("climate", "tropical_wet")), "Warm, humid conditions favour fungal disease: space plants and inspect leaves."),
]


def static_rules() -> list[Rule]:
    rules = classify_rules()
    rules += [Rule(i, 2, c, v, x, w) for i, c, v, x, w in COMPOSITE]
    rules += [Rule(i, 4, c, ADVICE_VAR, t, "Advice") for i, c, t in ADVICE]
    return rules


# ---------------------------------------------------------------- level 3: crop rules from TRAIN data
def build_crop_rules(train: pd.DataFrame, lo_q: float = 0.01, hi_q: float = 0.99, decimals: int = 1) -> list[Rule]:
    """One rule per crop: every feature must lie inside that crop's [lo_q, hi_q] training range."""
    scale = 10 ** decimals
    rules = []
    for crop, g in train.groupby(TARGET):
        conds = []
        for f in FEATURES:
            lo = math.floor(g[f].quantile(lo_q) * scale) / scale
            hi = math.ceil(g[f].quantile(hi_q) * scale) / scale
            conds += [Cond(f, ">=", lo), Cond(f, "<=", hi)]
        rules.append(Rule(f"R3_{crop}", 3, tuple(conds), GOAL_VAR, crop,
                          f"{crop} grew within these ranges in the training data ({lo_q:.0%}-{hi_q:.0%} percentiles)"))
    return rules


def save_crop_rules(rules: list[Rule], path: Path = CROP_RULES_FILE) -> None:
    Path(path).write_text(json.dumps([r.to_dict() for r in rules], indent=1))


def load_rule_base(crop_file: Path = CROP_RULES_FILE) -> list[Rule]:
    crop_file = Path(crop_file)
    if not crop_file.exists():
        raise FileNotFoundError(f"{crop_file} missing. Run `python -m src.rules` after `python -m src.data`.")
    return static_rules() + [Rule.from_dict(d) for d in json.loads(crop_file.read_text())]


# ---------------------------------------------------------------- one-pass inference (full chaining engine = Day 22-24)
def holds(cond: Cond, readings: dict, facts: set) -> bool:
    if cond.numeric:
        return cond.var in readings and OPS[cond.op](readings[cond.var], cond.val)
    return (cond.var, cond.val) in facts


def infer_by_level(rules: list[Rule], readings: dict):
    """Fire rules level by level. Returns (facts, fired_rules). Placeholder for the real chainer."""
    facts: set = set()
    fired: list[Rule] = []
    for level in sorted({r.level for r in rules}):
        new = [r for r in rules if r.level == level and all(holds(c, readings, facts) for c in r.conds)]
        for r in new:
            facts.add((r.var, r.val))
        fired += new
    return facts, fired


# ---------------------------------------------------------------- validation and coverage
def validate(rules: list[Rule], min_rules: int = 30) -> list[str]:
    problems = []
    ids = [r.id for r in rules]
    if len(ids) != len(set(ids)):
        problems.append("duplicate rule ids")
    if len(rules) < min_rules:
        problems.append(f"only {len(rules)} rules (< {min_rules})")
    produced = {}
    for r in rules:
        produced.setdefault(r.var, set()).add(r.level)
    for r in rules:
        for c in r.conds:
            if c.op not in OPS:
                problems.append(f"{r.id}: bad operator {c.op}")
            if c.numeric:
                continue
            lv = produced.get(c.var)
            if not lv:
                problems.append(f"{r.id}: condition on {c.var}, which no rule produces")
            elif min(lv) >= r.level:
                problems.append(f"{r.id}: uses {c.var} produced at level {min(lv)} >= its own level {r.level}")
        if r.level == 3 and any(not c.numeric for c in r.conds):
            problems.append(f"{r.id}: crop rules must use readings only")
    return problems


def coverage_report(crop_rules: list[Rule], df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """How often each crop's own rule accepts its rows, and how many rules accept each row."""
    masks = {}
    for r in crop_rules:
        m = pd.Series(True, index=df.index)
        for c in r.conds:
            m &= OPS[c.op](df[c.var], c.val)
        masks[r.val] = m
    masks = pd.DataFrame(masks)
    per_crop = pd.DataFrame({
        "own_rule_recall": {c: masks.loc[df[TARGET] == c, c].mean() for c in masks.columns},
        "rows_accepted_by_rule": masks.sum(),
    }).round(3)
    n_match = masks.sum(axis=1)
    own = pd.Series([masks.at[i, l] for i, l in zip(df.index, df[TARGET])], index=df.index)
    summary = {"mean_own_rule_recall": round(float(own.mean()), 3),
               "rows_matched_by_no_rule": round(float((n_match == 0).mean()), 3),
               "mean_rules_matching_a_row": round(float(n_match.mean()), 2),
               "rows_with_exactly_one_rule": round(float((n_match == 1).mean()), 3)}
    return per_crop, summary


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default=str(PROC_DIR / "train.csv"))
    ap.add_argument("--test", default=str(PROC_DIR / "test.csv"))
    ap.add_argument("--out", default=str(CROP_RULES_FILE))
    ap.add_argument("--results", default=str(RESULTS_DIR))
    a = ap.parse_args(argv)

    train = pd.read_csv(a.train)
    crop_rules = build_crop_rules(train)           # fitted on TRAIN only: no test leakage
    save_crop_rules(crop_rules, a.out)
    rules = static_rules() + crop_rules
    problems = validate(rules)
    print(f"Rule base: {len(rules)} rules "
          f"({', '.join(f'{LEVEL_NAMES[l]}={sum(r.level == l for r in rules)}' for l in LEVEL_NAMES)})")
    print("Validation:", "OK" if not problems else problems)

    per_crop, tr_sum = coverage_report(crop_rules, train)
    res = Path(a.results); res.mkdir(parents=True, exist_ok=True)
    per_crop.to_csv(res / "rule_base_coverage_train.csv")
    print("Train coverage:", tr_sum)
    if Path(a.test).exists():          # reporting only; the rules never saw these rows
        _, te_sum = coverage_report(crop_rules, pd.read_csv(a.test))
        print("Test coverage :", te_sum)
    (res / "rule_base.txt").write_text("\n".join(f"{r.id}: {r.text()}" for r in rules))


if __name__ == "__main__":
    main()
