"""Plain-English names and sentences for the app."""
from __future__ import annotations

import pandas as pd

from .engine import crop_ranges
from .rules import ADVICE_VAR, GOAL_VAR, Rule

FEATURE_LABELS = {"N": "Nitrogen", "P": "Phosphorus", "K": "Potassium", "temperature": "Temperature",
                  "humidity": "Humidity", "ph": "Soil pH", "rainfall": "Rainfall"}
UNIT_SUFFIX = {"N": " kg/ha", "P": " kg/ha", "K": " kg/ha", "temperature": " °C", "humidity": "%",
               "ph": "", "rainfall": " mm"}
VAR_LABELS = {"n_class": "Nitrogen level", "p_class": "Phosphorus level", "k_class": "Potassium level",
              "temp_class": "Temperature", "humidity_class": "Humidity", "ph_class": "Soil acidity",
              "rain_class": "Rainfall", "climate": "Climate", "water": "Water supply",
              "nutrients": "Nutrient profile"}
CROP_NAMES = {"kidneybeans": "kidney beans", "pigeonpeas": "pigeon peas", "mothbeans": "moth beans",
              "mungbean": "mung bean", "blackgram": "black gram"}


def feature_label(f: str, with_unit: bool = False) -> str:
    name = FEATURE_LABELS.get(f, f)
    unit = UNIT_SUFFIX.get(f, "").strip()
    return f"{name} ({unit})" if with_unit and unit else name


def var_label(var: str) -> str:
    return FEATURE_LABELS.get(var) or VAR_LABELS.get(var, var.replace("_", " ").capitalize())


def val_label(v) -> str:
    return str(v).replace("_", " ")


def crop_label(crop: str) -> str:
    text = CROP_NAMES.get(crop, crop)
    return text[:1].upper() + text[1:]


def fmt_value(f: str, v: float) -> str:
    return f"{v:g}{UNIT_SUFFIX.get(f, '')}"


def _range_phrase(f: str, conds: list) -> str:
    lo = next((c for c in conds if c.op in (">=", ">")), None)
    hi = next((c for c in conds if c.op in ("<", "<=")), None)
    u = UNIT_SUFFIX.get(f, "")
    if lo and hi:
        if hi.op == "<=":
            return f"between {lo.val:g} and {hi.val:g}{u}"
        return f"from {lo.val:g} up to {hi.val:g}{u}"
    if lo:
        return f"{'at least' if lo.op == '>=' else 'above'} {lo.val:g}{u}"
    return f"{'below' if hi.op == '<' else 'at most'} {hi.val:g}{u}"


def conds_text(rule: Rule) -> str:
    parts, by_feature = [], {}
    for c in rule.conds:
        if c.numeric:
            if c.var not in by_feature:
                by_feature[c.var] = []
                parts.append(("num", c.var))
            by_feature[c.var].append(c)
        else:
            parts.append(("sym", c))
    out = []
    for kind, x in parts:
        out.append(f"{feature_label(x)} is {_range_phrase(x, by_feature[x])}" if kind == "num"
                   else f"{var_label(x.var)} is {val_label(x.val)}")
    return " and ".join(out)


def conclusion(rule: Rule) -> str:
    if rule.var == ADVICE_VAR:
        return rule.val.rstrip(".")
    if rule.var == GOAL_VAR:
        return f"{crop_label(rule.val)} suits these conditions"
    return f"{var_label(rule.var)} is {val_label(rule.val)}"


def rule_to_english(rule: Rule) -> str:
    """One sentence explaining why the rule fired (used for the step-by-step trace)."""
    if rule.level == 3:
        return f"{crop_label(rule.val)} suits these conditions because all seven readings are inside its usual range."
    if rule.level == 4:
        return f"Advice: {rule.val}"
    return f"{conclusion(rule)} because {conds_text(rule)}."


def bands_table(rules: list[Rule]) -> pd.DataFrame:
    rows = []
    for r in rules:
        if r.level != 1:
            continue
        feat = r.conds[0].var
        phrase = _range_phrase(feat, list(r.conds))
        rows.append({"Reading": feature_label(feat), "Counts as": val_label(r.val), "When the value is": phrase})
    return pd.DataFrame(rows)


def composite_sentences(rules: list[Rule]) -> list[str]:
    groups: dict = {}
    for r in rules:
        if r.level == 2:
            groups.setdefault((r.var, r.val), []).append(conds_text(r))
    return [f"{var_label(v)} is {val_label(x)} when " + ", or when ".join(c) + "." for (v, x), c in groups.items()]


def advice_sentences(rules: list[Rule]) -> list[str]:
    return [r.val for r in rules if r.level == 4]   # each advice text already states its reason


def crop_range_table(rules: list[Rule]) -> pd.DataFrame:
    feats = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
    rows = {}
    for crop, rng in crop_ranges(rules).items():
        rows[crop_label(crop)] = {feature_label(f, with_unit=True): f"{rng[f][0]:g} – {rng[f][1]:g}" for f in feats}
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("Crop")
