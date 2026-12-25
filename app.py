"""AgriAdvisor: Streamlit entry point (skeleton).

Today: 7 input sliders, rule-based classification of the readings, matching crop rules and advice.
Later:  KNN/SVM top-3 (src/models.py), forward/backward chaining, hybrid ranking and rule trace.
"""
import streamlit as st

from src.config import FEATURES, UI_RANGES, UNITS, CROP_RULES_FILE
from src.rules import ADVICE_VAR, GOAL_VAR, infer_by_level, load_rule_base

st.set_page_config(page_title="AgriAdvisor", page_icon="🌱", layout="wide")
st.title("🌱 AgriAdvisor")
st.caption("Expert system + machine learning crop recommendation")


@st.cache_resource
def get_rules():
    return load_rule_base()


if not CROP_RULES_FILE.exists():
    st.error("Rule base not built yet. Run `python -m src.data` then `python -m src.rules`.")
    st.stop()
rules = get_rules()

st.sidebar.header("Soil and weather readings")
readings = {}
for f in FEATURES:
    lo, hi = UI_RANGES[f]
    is_int = f in ("N", "P", "K")
    default = (lo + hi) / 2
    readings[f] = st.sidebar.slider(
        f"{f} {('(' + UNITS[f] + ')') if UNITS[f] else ''}".strip(),
        float(lo), float(hi), float(int(default) if is_int else round(default, 1)),
        step=1.0 if is_int else 0.1)

if st.sidebar.button("Recommend", type="primary"):
    facts, fired = infer_by_level(rules, readings)
    crops = sorted(v for k, v in facts if k == GOAL_VAR)
    advice = sorted(v for k, v in facts if k == ADVICE_VAR)

    left, right = st.columns(2)
    with left:
        st.subheader("Crops whose rules accept these readings")
        st.write(", ".join(crops) if crops else "No crop rule matches. Try adjusting the readings.")
        st.info("Placeholder: KNN/SVM ranking and the hybrid top-3 are added next.")
        st.subheader("Advice")
        for a in advice:
            st.write("• " + a)
    with right:
        st.subheader("Rule trace")
        for r in fired:
            st.text(f"{r.id}: {r.text()}")
else:
    st.write("Set the readings on the left and press **Recommend**.")
