"""
10-Year CHD Risk Studio - Streamlit app
Loads the fitted, calibrated scikit-learn pipeline saved by the notebook (models/chd_model.joblib).
The app never retrains anything.
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ----------------------------------------------------------------------------- page setup
st.set_page_config(page_title="CHD Risk Studio", page_icon="🫀", layout="wide", initial_sidebar_state="expanded")

MODEL_PATH = Path(__file__).parent / "models" / "chd_model.joblib"

st.markdown(
    """
<style>
.block-container {padding-top: 1.6rem; padding-bottom: 2rem; max-width: 1250px;}
.hero {background: linear-gradient(120deg,#0b3c5d 0%,#1d7a8c 62%,#2a9d8f 100%); color: #fff;
       padding: 24px 30px; border-radius: 18px; margin-bottom: 1rem;}
.hero h1 {margin: 0; font-size: 2rem; color: #fff;}
.hero p {margin: .35rem 0 0 0; opacity: .92; font-size: 1.0rem;}
.kpi {border: 1px solid rgba(128,128,128,.28); border-radius: 14px; padding: 14px 18px;
      background: rgba(128,128,128,.07); height: 100%;}
.kpi .l {font-size: .74rem; opacity: .7; text-transform: uppercase; letter-spacing: .07em;}
.kpi .v {font-size: 1.85rem; font-weight: 700; line-height: 1.25;}
.kpi .s {font-size: .82rem; opacity: .75;}
.badge {display: inline-block; padding: 4px 14px; border-radius: 999px; font-weight: 700;
        font-size: .9rem; color: #fff;}
.note {border-left: 4px solid #2a9d8f; background: rgba(42,157,143,.10); padding: 10px 14px;
       border-radius: 6px; font-size: .92rem;}
.warnbox {border-left: 4px solid #e8a33d; background: rgba(232,163,61,.12); padding: 10px 14px;
          border-radius: 6px; font-size: .92rem;}
div[data-testid="stTabs"] button {font-weight: 600;}
</style>
""",
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------------------- constants
LABEL = {"age": "Age", "education": "Education", "sex": "Sex", "is_smoking": "Current smoker",
         "cigsPerDay": "Cigarettes / day", "BPMeds": "BP medication", "prevalentStroke": "Prior stroke",
         "prevalentHyp": "Hypertension", "diabetes": "Diabetes", "totChol": "Total cholesterol",
         "sysBP": "Systolic BP", "diaBP": "Diastolic BP", "BMI": "BMI", "heartRate": "Heart rate",
         "glucose": "Glucose"}
UNIT = {"age": "yrs", "cigsPerDay": "/day", "totChol": "mg/dL", "sysBP": "mmHg", "diaBP": "mmHg",
        "BMI": "kg/m²", "heartRate": "bpm", "glucose": "mg/dL"}
EDU = {1: "Some high school", 2: "High school / GED", 3: "Some college / vocational", 4: "College graduate"}
GREEN, AMBER, RED, TEAL, NAVY = "#4C9F70", "#E8A33D", "#D1495B", "#2A9D8F", "#0B3C5D"

DEFAULTS = dict(age=50, sex="Female", education=2, smoker=False, cigs=0, bpmeds=False, stroke=False, hyp=False,
                diabetes=False, chol=200, sysbp=120, diabp=80, bmi=25.0, hr=75, glucose=85)
PRESETS = {
    "Custom (my own values)": None,
    "Example: lower-risk, 38-year-old woman": dict(age=38, sex="Female", education=4, smoker=False, cigs=0, bpmeds=False,
        stroke=False, hyp=False, diabetes=False, chol=185, sysbp=112, diabp=72, bmi=22.5, hr=68, glucose=82),
    "Example: middle-aged man, borderline values": dict(age=55, sex="Male", education=2, smoker=True, cigs=10, bpmeds=False,
        stroke=False, hyp=False, diabetes=False, chol=235, sysbp=135, diabp=86, bmi=27.5, hr=78, glucose=92),
    "Example: older smoker with hypertension": dict(age=62, sex="Male", education=1, smoker=True, cigs=20, bpmeds=True,
        stroke=False, hyp=True, diabetes=False, chol=250, sysbp=158, diabp=94, bmi=29.5, hr=82, glucose=105),
}

# ----------------------------------------------------------------------------- model loading
@st.cache_resource(show_spinner="Loading model…")
def load_bundle():
    return joblib.load(MODEL_PATH)


try:
    bundle = load_bundle()
    model, meta = bundle["model"], bundle["metadata"]
except Exception as exc:  # missing file, or scikit-learn version mismatch
    st.error(
        "Cannot load the saved model. Run the notebook (it recreates `models/chd_model.joblib`) and make sure you "
        "installed `requirements.txt` in the same environment.\n\n"
        f"Technical detail: `{type(exc).__name__}: {exc}`"
    )
    st.stop()

FEATURES = meta["features"]
CONT = meta["continuous"]
BOUNDS = meta["bounds"]
THR = meta["threshold"]
PREV = meta["prevalence"]


def risk_batch(rows: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(rows[FEATURES])[:, 1]


@st.cache_resource(show_spinner=False)
def get_explainer():
    import shap
    fn = lambda d: model.predict_proba(pd.DataFrame(d, columns=FEATURES))[:, 1]
    return shap.Explainer(fn, meta["background"], algorithm="permutation", seed=42)


@st.cache_data(show_spinner=False)
def explain(values: tuple):
    """Return (per-feature contribution in probability units, baseline risk, method name)."""
    row = pd.DataFrame([dict(zip(FEATURES, values))])
    try:
        sv = get_explainer()(row)
        return sv.values[0].tolist(), float(sv.base_values[0]), "SHAP"
    except Exception:  # fallback: one-feature replacement by its reference value
        base = float(risk_batch(row)[0])
        alt = pd.concat([row.assign(**{f: meta["reference"][f]}) for f in FEATURES], ignore_index=True)
        return (base - risk_batch(alt)).tolist(), base, "Replacement sensitivity"


def band(p: float):
    if p < 0.10:
        return "Lower", GREEN
    if p < 0.20:
        return "Intermediate", AMBER
    return "Higher", RED


def fmt(feature, v):
    if feature == "sex":
        return "Male" if v >= 0.5 else "Female"
    if feature in meta["binary"]:
        return "Yes" if v >= 0.5 else "No"
    if feature == "education":
        return EDU.get(int(v), str(v))
    return f"{v:g} {UNIT.get(feature, '')}".strip()


def card(label, value, sub=""):
    return f'<div class="kpi"><div class="l">{label}</div><div class="v">{value}</div><div class="s">{sub}</div></div>'


def style(fig, h=340):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=40, b=10), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", font=dict(size=13))
    return fig


# ----------------------------------------------------------------------------- sidebar inputs
for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)
st.session_state.setdefault("preset", "Custom (my own values)")


def apply_preset():
    vals = PRESETS[st.session_state["preset"]]
    if vals:
        for k, v in vals.items():
            st.session_state[k] = v


with st.sidebar:
    st.markdown("## 🩺 Patient profile")
    st.selectbox("Quick start", list(PRESETS), key="preset", on_change=apply_preset)

    with st.expander("👤 Demographics", expanded=True):
        st.slider("Age (years)", 25, 90, key="age")
        st.radio("Sex", ["Female", "Male"], key="sex", horizontal=True)
        st.selectbox("Education", list(EDU), format_func=lambda x: f"{x} – {EDU[x]}", key="education")

    with st.expander("🚬 Lifestyle & history", expanded=True):
        st.toggle("Current smoker", key="smoker")
        if not st.session_state["smoker"]:
            st.session_state["cigs"] = 0
        st.slider("Cigarettes per day", 0, 70, key="cigs", disabled=not st.session_state["smoker"])
        st.toggle("Takes blood-pressure medication", key="bpmeds")
        st.toggle("Prior stroke", key="stroke")
        st.toggle("Diagnosed hypertension", key="hyp")
        st.toggle("Diabetes", key="diabetes")

    with st.expander("🧪 Measurements", expanded=True):
        st.slider("Total cholesterol (mg/dL)", 100, 700, key="chol")
        c1, c2 = st.columns(2)
        with c1:
            st.slider("Systolic BP", 80, 300, key="sysbp")
        with c2:
            st.slider("Diastolic BP", 45, 150, key="diabp")
        st.slider("BMI (kg/m²)", 14.0, 60.0, step=0.1, key="bmi")
        st.slider("Heart rate (bpm)", 40, 150, key="hr")
        st.slider("Glucose (mg/dL)", 40, 400, key="glucose")

    st.caption("Values update the result instantly. Nothing you enter is stored.")

S = st.session_state
patient = {
    "age": S.age, "education": S.education, "sex": 1 if S.sex == "Male" else 0, "is_smoking": int(S.smoker),
    "cigsPerDay": S.cigs if S.smoker else 0, "BPMeds": int(S.bpmeds), "prevalentStroke": int(S.stroke),
    "prevalentHyp": int(S.hyp), "diabetes": int(S.diabetes), "totChol": S.chol, "sysBP": S.sysbp, "diaBP": S.diabp,
    "BMI": S.bmi, "heartRate": S.hr, "glucose": S.glucose,
}
row = pd.DataFrame([patient])[FEATURES]

# ----------------------------------------------------------------------------- hero
st.markdown(
    """<div class="hero"><h1>🫀 CHD Risk Studio</h1>
<p>Estimate the 10-year risk of coronary heart disease, see <b>why</b> the model says so, and explore how reliable it is.</p></div>""",
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------------------- input validation
if patient["sysBP"] <= patient["diaBP"]:
    st.error("Systolic blood pressure must be higher than diastolic blood pressure. Please adjust the values in the sidebar.")
    st.stop()

outside = [f"{LABEL[c]} ({patient[c]:g} outside {BOUNDS[c][0]:g}–{BOUNDS[c][1]:g})" for c in CONT
           if not BOUNDS[c][0] <= patient[c] <= BOUNDS[c][1]]

risk = float(risk_batch(row)[0])
band_name, band_color = band(risk)
contrib, base, method = explain(tuple(float(patient[f]) for f in FEATURES))

tab1, tab2, tab3, tab4 = st.tabs(["🩺 Risk assessment", "🔬 What-if explorer", "📈 Model performance", "ℹ️ About & limits"])

# ============================================================================= TAB 1
with tab1:
    if outside:
        st.markdown('<div class="warnbox">⚠️ <b>Outside the range the model was trained on:</b> ' + "; ".join(outside) +
                    ". Predictions here are extrapolations and less reliable.</div>", unsafe_allow_html=True)
        st.write("")

    g_col, k_col = st.columns([1.15, 1])
    with g_col:
        axis_max = 50 if risk <= 0.5 else 100
        fig = go.Figure(go.Indicator(
            mode="gauge+number", value=risk * 100, number={"suffix": "%", "font": {"size": 54}},
            title={"text": "Estimated 10-year CHD risk", "font": {"size": 16}},
            gauge={"axis": {"range": [0, axis_max], "ticksuffix": "%"}, "bar": {"color": band_color, "thickness": 0.28},
                   "steps": [{"range": [0, 10], "color": "rgba(76,159,112,.28)"},
                             {"range": [10, 20], "color": "rgba(232,163,61,.28)"},
                             {"range": [20, axis_max], "color": "rgba(209,73,91,.28)"}],
                   "threshold": {"line": {"color": NAVY, "width": 4}, "thickness": 0.85, "value": THR * 100}}))
        st.plotly_chart(style(fig, 310), width="stretch")
        st.caption(f"Colour bands (<10%, 10–20%, ≥20%) follow a common risk-communication convention. "
                   f"Dark marker = model screening threshold ({THR:.0%}).")
    with k_col:
        st.markdown(f'<span class="badge" style="background:{band_color}">{band_name} risk band</span>', unsafe_allow_html=True)
        st.write("")
        a, b = st.columns(2)
        a.markdown(card("Risk", f"{risk:.1%}", "calibrated 10-year estimate"), unsafe_allow_html=True)
        b.markdown(card("vs average", f"{risk / PREV:.1f}×", f"average in data: {PREV:.1%}"), unsafe_allow_html=True)
        st.write("")
        flagged = risk >= THR
        st.markdown(card("Screening flag", "Above threshold" if flagged else "Below threshold",
                         f"threshold {THR:.0%} (catches ~{meta['metrics_tuned']['Recall']:.0%} of future cases; "
                         f"{1 - meta['metrics_tuned']['Precision']:.0%} of flags are false alarms)"), unsafe_allow_html=True)

    st.markdown("### Why this estimate?")
    order = np.argsort(-np.abs(contrib))[:9][::-1]
    names = [f"{LABEL[FEATURES[i]]} = {fmt(FEATURES[i], patient[FEATURES[i]])}" for i in order]
    vals = [contrib[i] * 100 for i in order]
    fig = go.Figure(go.Bar(x=vals, y=names, orientation="h", marker_color=[RED if v > 0 else GREEN for v in vals],
                           text=[f"{v:+.1f} pp" for v in vals], textposition="outside"))
    fig.update_layout(xaxis_title="Contribution to risk (percentage points)", yaxis_title=None)
    fig.add_vline(x=0, line_color="gray")
    st.plotly_chart(style(fig, 360), width="stretch")
    up = [LABEL[FEATURES[i]] for i in np.argsort(-np.array(contrib))[:3] if contrib[i] > 0.002]
    down = [LABEL[FEATURES[i]] for i in np.argsort(np.array(contrib))[:3] if contrib[i] < -0.002]
    txt = f"Starting from the average risk of **{base:.1%}**, "
    txt += ("**" + ", ".join(up) + "** push the estimate up" if up else "no single input pushes the estimate up much")
    txt += (" while **" + ", ".join(down) + "** pull it down." if down else ".")
    st.markdown(f'<div class="note">{txt}<br><small>Method: {method}. These are the model\'s learned associations, '
                f'not proven causes.</small></div>', unsafe_allow_html=True)

    st.markdown("### Where does this person sit compared with the study population?")
    ref = meta["reference_data"]
    pct = {c: float((ref[c].dropna() <= patient[c]).mean() * 100) for c in CONT}
    cols = list(pct)
    fig = go.Figure(go.Bar(x=[pct[c] for c in cols], y=[f"{LABEL[c]} ({patient[c]:g} {UNIT[c]})" for c in cols], orientation="h",
                           marker_color=[RED if pct[c] >= 80 else AMBER if pct[c] >= 60 else TEAL for c in cols],
                           text=[f"P{pct[c]:.0f}" for c in cols], textposition="outside"))
    fig.update_layout(xaxis=dict(range=[0, 110], title="Percentile in the development sample"), yaxis=dict(autorange="reversed"))
    st.plotly_chart(style(fig, 330), width="stretch")

    out = pd.DataFrame([{**patient, "risk_10y_CHD": round(risk, 4), "risk_band": band_name,
                         "above_screening_threshold": bool(flagged)}])
    st.download_button("⬇️ Download this assessment (CSV)", out.to_csv(index=False).encode(), "chd_assessment.csv", "text/csv")
    st.caption("⚠️ Educational demonstration only. This is **not** a medical diagnosis; talk to a healthcare professional.")

# ============================================================================= TAB 2
with tab2:
    st.markdown("### Explore how the model responds")
    st.write("Pick one measurement and see how the estimated risk changes while every other input stays as entered in the sidebar.")
    feat = st.selectbox("Measurement to vary", CONT, index=CONT.index("sysBP"), format_func=lambda c: f"{LABEL[c]} ({UNIT[c]})")
    lo, hi = BOUNDS[feat]
    xs = np.linspace(lo, hi, 45)
    sweep = pd.concat([row.assign(**{feat: x}) for x in xs], ignore_index=True)
    ys = risk_batch(sweep) * 100
    fig = go.Figure()
    fig.add_hrect(y0=0, y1=10, fillcolor=GREEN, opacity=.10, line_width=0)
    fig.add_hrect(y0=10, y1=20, fillcolor=AMBER, opacity=.10, line_width=0)
    fig.add_hrect(y0=20, y1=max(25, ys.max() * 1.1), fillcolor=RED, opacity=.10, line_width=0)
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=TEAL, width=3), name="Estimated risk"))
    fig.add_trace(go.Scatter(x=[patient[feat]], y=[risk * 100], mode="markers", marker=dict(size=14, color=NAVY, line=dict(width=2, color="white")),
                             name="Current value"))
    fig.update_layout(xaxis_title=f"{LABEL[feat]} ({UNIT[feat]})", yaxis_title="10-year CHD risk (%)", showlegend=True,
                      legend=dict(orientation="h", y=1.12))
    st.plotly_chart(style(fig, 380), width="stretch")

    st.markdown("### Scenario comparison")
    scen = {}
    if patient["is_smoking"]:
        scen["Stop smoking"] = {"is_smoking": 0, "cigsPerDay": 0}
    if patient["sysBP"] > 120:
        scen["Blood pressure to 120/80"] = {"sysBP": 120, "diaBP": min(patient["diaBP"], 80)}
    if patient["totChol"] > 200:
        scen["Cholesterol to 200 mg/dL"] = {"totChol": 200}
    if patient["BMI"] > 24.9:
        scen["BMI to 24.9"] = {"BMI": 24.9}
    if patient["glucose"] > 100:
        scen["Glucose to 90 mg/dL"] = {"glucose": 90}
    if len(scen) > 1:
        allc = {}
        for v in scen.values():
            allc.update(v)
        scen["All of the above"] = allc
    if scen:
        base_rows = [row.assign(**v) for v in scen.values()]
        new = risk_batch(pd.concat(base_rows, ignore_index=True)) * 100
        delta = new - risk * 100
        fig = go.Figure(go.Bar(x=delta, y=list(scen), orientation="h", marker_color=[GREEN if d < 0 else RED for d in delta],
                               text=[f"{d:+.1f} pp → {n:.1f}%" for d, n in zip(delta, new)], textposition="outside"))
        fig.update_layout(xaxis_title="Change in estimated risk (percentage points)", yaxis=dict(autorange="reversed"))
        fig.add_vline(x=0, line_color="gray")
        st.plotly_chart(style(fig, 80 + 55 * len(scen)), width="stretch")
        st.markdown('<div class="note">These are <b>model sensitivities</b>: what the fitted model would output if one value were '
                    'different. They are associations learned from one dataset, <b>not a promise</b> that changing a value will '
                    'lower real-world risk.</div>', unsafe_allow_html=True)
    else:
        st.info("Every modifiable value is already in a typical healthy range, so there is no scenario to compare.")

# ============================================================================= TAB 3
with tab3:
    st.markdown("### How good is the model?")
    st.caption(f"Final test on {meta['n_test']} held-out people ({meta['n_test_pos']} CHD cases) that were never used for "
               f"training, tuning, calibration or choosing the threshold. Model: **{meta['model_name']}** "
               f"({meta['preprocessing']}), calibrated.")
    pm, mt = meta["prob_metrics"], meta["metrics_tuned"]
    lo_ci, hi_ci = meta["holdout_auc_ci"]
    c = st.columns(5)
    c[0].markdown(card("ROC-AUC (holdout)", f"{pm['ROC-AUC']:.3f}", f"95% CI {lo_ci:.2f}–{hi_ci:.2f}"), unsafe_allow_html=True)
    c[1].markdown(card("ROC-AUC (5-fold CV)", f"{meta['cv_auc']:.3f}", "development data"), unsafe_allow_html=True)
    c[2].markdown(card("Recall", f"{mt['Recall']:.0%}", f"at threshold {THR:.0%}"), unsafe_allow_html=True)
    c[3].markdown(card("Precision", f"{mt['Precision']:.0%}", "share of flags that are real"), unsafe_allow_html=True)
    c[4].markdown(card("Brier score", f"{pm['Brier']:.3f}", f"base-rate guess: {meta['brier_base']:.3f}"), unsafe_allow_html=True)
    st.write("")

    r1, r2 = st.columns(2)
    with r1:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=meta["roc"]["fpr"], y=meta["roc"]["tpr"], mode="lines", line=dict(color=TEAL, width=3),
                                 fill="tozeroy", fillcolor="rgba(42,157,143,.15)", name="Model"))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="gray"), name="Chance"))
        fig.update_layout(title=f"ROC curve (AUC {pm['ROC-AUC']:.3f})", xaxis_title="False-positive rate", yaxis_title="True-positive rate",
                          legend=dict(orientation="h", y=-0.25))
        st.plotly_chart(style(fig, 360), width="stretch")
    with r2:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=meta["pr"]["recall"], y=meta["pr"]["precision"], mode="lines", line=dict(color=NAVY, width=3), name="Model"))
        fig.add_hline(y=meta["n_test_pos"] / meta["n_test"], line_dash="dash", line_color="gray", annotation_text="no-skill (base rate)")
        fig.update_layout(title=f"Precision–recall (AP {pm['Average precision']:.2f})", xaxis_title="Recall", yaxis_title="Precision")
        st.plotly_chart(style(fig, 360), width="stretch")

    r3, r4 = st.columns(2)
    with r3:
        cm = np.array(meta["confusion"])
        fig = go.Figure(go.Heatmap(z=cm, x=["Predicted: no CHD", "Predicted: CHD"], y=["Actual: no CHD", "Actual: CHD"], colorscale="Teal",
                                   text=cm, texttemplate="%{text}", textfont=dict(size=20), showscale=False))
        fig.update_layout(title=f"Confusion matrix at threshold {THR:.0%}", yaxis=dict(autorange="reversed"))
        st.plotly_chart(style(fig, 330), width="stretch")
    with r4:
        cal = meta["calibration"]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=[0, max(cal["mean_pred"] + cal["frac_pos"]) * 1.1], y=[0, max(cal["mean_pred"] + cal["frac_pos"]) * 1.1],
                                 mode="lines", line=dict(dash="dash", color="gray"), name="Perfect"))
        fig.add_trace(go.Scatter(x=cal["mean_pred"], y=cal["frac_pos"], mode="lines+markers", line=dict(color=RED, width=3),
                                 marker=dict(size=9), name="Model"))
        fig.update_layout(title="Calibration: predicted vs observed risk", xaxis_title="Mean predicted risk", yaxis_title="Observed CHD fraction",
                          legend=dict(orientation="h", y=-0.25))
        st.plotly_chart(style(fig, 330), width="stretch")

    r5, r6 = st.columns(2)
    with r5:
        comp = pd.DataFrame(meta["comparison"]).sort_values("tuned AUC")
        fig = go.Figure(go.Bar(x=comp["tuned AUC"], y=comp["model"], orientation="h", error_x=dict(type="data", array=comp["tuned AUC SD"]),
                               marker_color=[NAVY if m == meta["model_name"] else "rgba(128,128,128,.55)" for m in comp["model"]],
                               text=[f"{v:.3f}" for v in comp["tuned AUC"]], textposition="inside"))
        fig.update_layout(title="6 algorithms compared (tuned, 5-fold CV AUC)", xaxis=dict(range=[0.5, 0.8], title="ROC-AUC"))
        st.plotly_chart(style(fig, 340), width="stretch")
    with r6:
        imp = pd.Series(meta["shap_importance"]).sort_values().tail(10)
        fig = go.Figure(go.Bar(x=imp.values * 100, y=[LABEL[i] for i in imp.index], orientation="h", marker_color=TEAL))
        fig.update_layout(title="Global feature importance (mean |SHAP|)", xaxis_title="Average effect on risk (percentage points)")
        st.plotly_chart(style(fig, 340), width="stretch")

    with st.expander("Detailed metrics table"):
        tbl = pd.DataFrame({"threshold 0.50": meta["metrics_default"], f"tuned threshold {THR:.2f}": meta["metrics_tuned"]}).round(3)
        st.dataframe(tbl, width="stretch")
        st.dataframe(pd.Series(pm, name="threshold-free").round(3).to_frame(), width="stretch")
    with st.expander("Why is the AUC ≈ 0.71 and not 0.95?"):
        lv = meta["leaky_vs_honest"]
        st.write(
            f"An earlier version of this project reported an AUC around {lv['leaky_auc']:.2f}. It created synthetic patients with SMOTE "
            "*before* splitting the data and imputed missing values using all rows, so near-copies of training patients ended up in the "
            f"test set. With a proper split the same kind of model scores about {lv['honest_auc']:.2f}, which is typical for risk scores built "
            "from routine measurements. The honest number is the one to trust.")

# ============================================================================= TAB 4
with tab4:
    a, b = st.columns(2)
    with a:
        st.markdown("### Data & method")
        st.markdown(f"""
- **Data:** {meta['n_train'] + meta['n_test']:,} people from a Framingham-style health survey; target = CHD within 10 years (≈{PREV:.0%} positive).
- **Inputs (15):** age, sex, education, smoking, cigarettes/day, BP medication, prior stroke, hypertension, diabetes, cholesterol, systolic/diastolic BP, BMI, heart rate, glucose.
- **Pipeline:** median/mode imputation → scaling → **{meta['model_name']}** (`{meta['best_params']}`) → sigmoid calibration. All fitted on the 80% development split only.
- **Selection:** 6 algorithms compared with stratified 5-fold CV and small grid searches, scored by ROC-AUC.
- **Threshold:** the highest cut-off that still catches 70% of cases in out-of-fold development predictions ({THR:.0%}).
- **Explanations:** SHAP values (local, in this app) and permutation importance (global, in the notebook).
        """)
    with b:
        st.markdown("### Limitations")
        st.markdown("""
- Moderate discrimination (AUC ≈ 0.7): a **screening aid, not a diagnosis**.
- Most flagged people never develop CHD (precision ≈ 26%); some who do are missed.
- Much of the ranking power comes from **age**; within an age band the model is weak.
- One study population, one random split, only ~100 positive test cases: no external validation.
- Missing risk factors: family history, LDL/HDL, activity, diet.
- Rare flags (diabetes, prior stroke) get little weight because few patients have them.
- Explanations show what the model learned, **not causes**.
- The 10% / 20% colour bands are a communication convention, not validated clinical cut-offs for this model.
        """)
    st.markdown('<div class="warnbox"><b>Disclaimer.</b> This tool is for education and demonstration. It must not be used to make '
                'medical decisions. Always consult a qualified healthcare professional.</div>', unsafe_allow_html=True)
    st.caption(f"Model built with scikit-learn {meta['sklearn_version']}.")
