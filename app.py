"""AgriAdvisor: Streamlit app (Stage 3).

Tab 1  Hybrid recommendation: SVM top-3, each crop confirmed or flagged by the rules, with reasons.
Tab 2  Check a crop: backward chaining, can say "not yet decidable, I still need these readings".
Tab 3  Rule base: all rules in readable form.
"""
import json

import joblib
import pandas as pd
import streamlit as st

from src.backward import PROVED, REFUTED, backward_chain, index_rules
from src.config import CROP_RULES_FILE, FEATURES, UI_RANGES, UNITS
from src.engine import forward_chain
from src.hybrid import CONFIRMED, FLAGGED, HybridAdvisor
from src.models import MODELS_DIR
from src.rules import ADVICE_VAR, GOAL_VAR, load_rule_base

st.set_page_config(page_title="AgriAdvisor", page_icon="🌱", layout="wide")
st.title("🌱 AgriAdvisor")
st.caption("Machine learning ranks the crops; an expert system checks and explains each one.")

if not CROP_RULES_FILE.exists():
    st.error("Rule base missing. Run `python -m src.data` then `python -m src.rules`.")
    st.stop()


@st.cache_resource
def get_rules():
    return load_rule_base()


@st.cache_resource
def get_advisor():
    path = MODELS_DIR / "svm.joblib"
    if not path.exists():
        return None
    cfg_path = MODELS_DIR / "hybrid_config.json"
    penalty = json.loads(cfg_path.read_text())["penalty"] if cfg_path.exists() else 0.5
    return HybridAdvisor(get_rules(), joblib.load(path), penalty=penalty)


rules, advisor = get_rules(), get_advisor()
rule_index = index_rules(rules)
crops = sorted(r.val for r in rules if r.var == GOAL_VAR)

with st.sidebar.form("inputs"):
    st.header("Soil and weather readings")
    values = {}
    for f in FEATURES:
        lo, hi = UI_RANGES[f]
        is_int = f in ("N", "P", "K")
        mid = (lo + hi) / 2
        label = f"{f} ({UNITS[f]})" if UNITS[f] else f
        values[f] = st.slider(label, float(lo), float(hi), float(int(mid) if is_int else round(mid, 1)),
                              step=1.0 if is_int else 0.1)
    if st.form_submit_button("Recommend", type="primary"):
        st.session_state["readings"] = values

readings = st.session_state.get("readings")
tab1, tab2, tab3 = st.tabs(["Recommendation", "Check a crop", "Rule base"])

with tab1:
    if readings is None:
        st.write("Set the readings on the left and press **Recommend**.")
    elif advisor is None:
        st.info("No trained model found. Run `python -m src.models` and commit `models/`.")
    else:
        res = advisor.recommend(readings)
        top = res.top
        if top.status == CONFIRMED:
            st.success(f"Recommended crop: **{top.crop}** ({top.ml_prob:.0%} model confidence). "
                       "The rules confirm that all readings fit this crop.")
        else:
            st.warning(f"Recommended crop: **{top.crop}** ({top.ml_prob:.0%} model confidence), "
                       "but the rules flag some readings as outside the range seen for it in the training data. See the reasons below.")
        if res.changed:
            st.caption(f"The rules changed the order: the model alone would have said {res.ml_top1}.")
        table = pd.DataFrame([{"rank": i + 1, "crop": c.crop, "model confidence": f"{c.ml_prob:.0%}",
                               "rules": "✅ confirmed" if c.status == CONFIRMED else "⚠️ flagged",
                               "final score": f"{c.score:.2f}"} for i, c in enumerate(res.candidates)])
        st.dataframe(table, hide_index=True)
        for c in res.candidates:
            with st.expander(f"Why {c.crop}? ({'confirmed' if c.status == CONFIRMED else 'flagged'})"):
                for line in c.violated:
                    st.write("⚠️ " + line)
                for line in c.satisfied:
                    st.write("✅ " + line)
        if res.also_consider:
            st.info("The rules also accept: " + ", ".join(res.also_consider))

        chain = forward_chain(rules, readings)
        st.subheader("Advice")
        for a in chain.values(ADVICE_VAR) or ["No special soil or weather actions needed for these readings."]:
            st.write("• " + a)
        with st.expander(f"Forward-chaining trace ({len(chain.fired)} rules fired, {chain.seconds * 1000:.2f} ms)"):
            for line in chain.trace():
                st.text(line)
        st.caption(f"Recommendation computed in {res.seconds * 1000:.0f} ms.")

with tab2:
    st.write("Pick a crop and ask: **can I grow it with these readings?** "
             "Readings you mark as unknown are not guessed; the system tells you which ones it still needs.")
    crop = st.selectbox("Crop", crops)
    unknown = st.multiselect("Readings I do not know", FEATURES)
    if readings is None:
        st.write("Press **Recommend** in the sidebar first so there are readings to check.")
    else:
        known = {k: v for k, v in readings.items() if k not in unknown}
        pr = backward_chain(rules, (GOAL_VAR, crop), known, explain=True, index=rule_index)
        if pr.status == PROVED:
            st.success(f"Yes: the readings fit {crop}.")
        elif pr.status == REFUTED:
            st.error(f"No: the readings do not fit {crop}.")
        else:
            st.info("Cannot decide yet. Still needed: " + ", ".join(pr.missing))
        for line in pr.violated:
            st.write("⚠️ " + line)
        for line in pr.satisfied:
            st.write("✅ " + line)
        if pr.status == REFUTED and pr.missing:
            st.caption("Already ruled out; the unknown readings would not change this answer.")
        st.caption(f"{pr.rules_tried} rule tried, {pr.cond_evals} conditions checked, {pr.seconds * 1000:.2f} ms.")

with tab3:
    levels = {1: "Classify readings", 2: "Combine into situations", 3: "Crop suitability", 4: "Advice"}
    for lvl, name in levels.items():
        group = [r for r in rules if r.level == lvl]
        with st.expander(f"{name} ({len(group)} rules)"):
            st.code("\n".join(f"{r.id}: {r.text()}" for r in group), language=None)
