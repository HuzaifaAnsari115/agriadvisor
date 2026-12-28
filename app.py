"""AgriAdvisor: Streamlit entry point (Stage 2).

Input form -> KNN/SVM top-3 with confidence + expert-system suitable crops, advice and rule trace.
Stage 3 adds backward chaining and the hybrid ranking (ML ranks, rules validate).
"""
import joblib
import pandas as pd
import streamlit as st

from src.config import CROP_RULES_FILE, FEATURES, UI_RANGES, UNITS
from src.engine import crop_ranges, forward_chain, predict_expert
from src.models import MODELS_DIR, top_k
from src.rules import ADVICE_VAR, GOAL_VAR, load_rule_base

st.set_page_config(page_title="AgriAdvisor", page_icon="🌱", layout="wide")
st.title("🌱 AgriAdvisor")
st.caption("Expert system + machine learning crop recommendation")

if not CROP_RULES_FILE.exists():
    st.error("Rule base not built yet. Run `python -m src.data` then `python -m src.rules`.")
    st.stop()


@st.cache_resource
def get_rules():
    return load_rule_base()


@st.cache_resource
def get_models():
    return {n: joblib.load(MODELS_DIR / f"{n}.joblib") for n in ("knn", "svm") if (MODELS_DIR / f"{n}.joblib").exists()}


rules, models = get_rules(), get_models()
ranges = crop_ranges(rules)

with st.sidebar.form("inputs"):
    st.header("Soil and weather readings")
    readings = {}
    for f in FEATURES:
        lo, hi = UI_RANGES[f]
        is_int = f in ("N", "P", "K")
        mid = (lo + hi) / 2
        label = f"{f} ({UNITS[f]})" if UNITS[f] else f
        readings[f] = st.slider(label, float(lo), float(hi), float(int(mid) if is_int else round(mid, 1)),
                                step=1.0 if is_int else 0.1)
    go = st.form_submit_button("Recommend", type="primary")

if not go:
    st.write("Set the readings on the left and press **Recommend**.")
    st.stop()

chain = forward_chain(rules, readings)
suitable = chain.values(GOAL_VAR)
best, matched = predict_expert(ranges, suitable, readings)

left, right = st.columns(2)
with left:
    st.subheader("Machine learning: top 3 crops")
    if models:
        for name, model in models.items():
            st.markdown(f"**{name.upper()}**")
            st.dataframe(pd.DataFrame(top_k(model, readings), columns=["crop", "confidence"])
                         .style.format({"confidence": "{:.0%}"}), hide_index=True, use_container_width=True)
    else:
        st.info("No trained models found. Run `python -m src.models`.")
with right:
    st.subheader("Expert system")
    if matched:
        st.success("Rules accept: " + ", ".join(suitable))
    else:
        st.warning(f"No crop rule matches these readings exactly. Closest crop by ranges: {best}")
    st.markdown("**Advice**")
    for a in chain.values(ADVICE_VAR):
        st.write("• " + a)
    with st.expander(f"Rule trace ({len(chain.fired)} rules fired, {chain.seconds * 1000:.2f} ms)"):
        for line in chain.trace():
            st.text(line)

st.caption("Hybrid ranking (ML ranks, rules validate) and backward chaining are added in the next stage.")
