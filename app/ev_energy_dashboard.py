"""
EV Energy Consumption Prediction – Streamlit dashboard (v10, frozen specification)

Run from the FYP folder:
    streamlit run app/app_v10.py --theme.light.primaryColor "#1E8C4E" --theme.dark.primaryColor "#3DBE74"

- Loads the saved XGBoost model (models/xgboost.joblib). Nothing is retrained in the app.
- The model receives exactly 6 features, in the training order and units (no scaling/encoding was used in training).
- Trip distance and battery capacity are NOT model inputs. They are only used after the prediction.
- Values are read live from the project files. The only typed-in values are the CV RMSE scores and the
  battery specification (both labelled below).
"""
# ============================================================================ 1. IMPORTS
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ============================================================================ 2. CONFIGURATION
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR, MODEL_DIR, OUT_DIR = ROOT / "data" / "processed", ROOT / "models", ROOT / "outputs"
MODEL_PATH = MODEL_DIR / "xgboost.joblib"
RESULTS_PATH = OUT_DIR / "results_comparison.csv"
FINAL_MODEL = "XGBoost"

# The 6 model inputs: exact names and order used in training (notebooks 02 and 03)
FEATURES = ["avg_speed_kmh", "speed_std_kmh", "avg_pos_accel_ms2",
            "soc_start_pct", "ambient_temp_c", "gradient_pct"]
TARGET = "kwh_per_km"
META = {  # display name, unit, slider step, decimals, tooltip
    "avg_speed_kmh": ("Average Speed", "km/h", 1.0, 1, "Average speed over the road segment."),
    "speed_std_kmh": ("Speed Variation", "km/h", 0.5, 1, "How much the speed changes. High = stop-go traffic, low = smooth cruising."),
    "avg_pos_accel_ms2": ("Average Positive Acceleration", "m/s²", 0.01, 2,
                          "Average acceleration while speeding up (braking not included). 1 m/s² ≈ +3.6 km/h every second."),
    "soc_start_pct": ("State of Charge (SOC)", "%", 1.0, 1,
                      "Battery charge at the start (%). Used as a model input, and separately to estimate remaining energy for the range."),
    "ambient_temp_c": ("Ambient Temperature", "°C", 0.5, 1, "Outside air temperature."),
    "gradient_pct": ("Road Gradient", "%", 0.1, 1, "Road slope. Positive = uphill, negative = downhill."),
}
DRIVING = ["avg_speed_kmh", "speed_std_kmh", "avg_pos_accel_ms2", "soc_start_pct"]
ENVIRONMENT = ["ambient_temp_c", "gradient_pct"]

# ► Typed-in value 1: cross-validation RMSE (mean, std), 5-fold GroupKFold, from the "Notes for the report"
#   cells in notebooks 02 and 03 (not saved to a file by the notebooks). Update if the notebooks are re-run.
CV_RMSE = {"Linear Regression": (0.0768, 0.0134), "Random Forest": (0.0638, 0.0200), "XGBoost": (0.0597, 0.0169)}

# ► Typed-in value 2: vehicle and battery specification.
#   Vehicle (BMW i3, 60 Ah): TUM dataset, Steinstraeter et al. (2020), IEEE Dataport, DOI 10.21227/6jr9-5235.
#   Usable capacity (18.8 kWh): secondary specification source (EV Database, BMW i3 60 Ah). Not stated in the dataset.
VEHICLE = "BMW i3 (60 Ah)"
USABLE_KWH = 18.8

st.set_page_config(page_title="EV Energy Consumption", page_icon=":material/electric_car:", layout="wide",
                   initial_sidebar_state="expanded")
st.markdown("""
<style>
[data-testid="stAppDeployButton"] {display: none;}
.st-key-active_page a {background: rgba(46, 158, 91, 0.18) !important; border-radius: 0.5rem;}
.st-key-active_page a p, .st-key-active_page a span {color: #2E9E5B !important; font-weight: 600;}
/* Page titles: lighter and smaller, so the figures carry the page */
h1 {font-weight: 600 !important; font-size: 2.25rem !important; letter-spacing: -0.01em;}
/* Figures: fixed-width digits so values line up and do not shift when they change */
[data-testid="stMetricValue"], [data-testid="stSliderThumbValue"], .stNumberInput input {font-variant-numeric: tabular-nums;}
/* Predicted consumption: the main result on the Predict page */
.st-key-hero_result [data-testid="stMetricValue"] {font-size: 3rem; font-weight: 600; color: #2E9E5B;}
</style>""", unsafe_allow_html=True)


# ============================================================================ 3. HELPER FUNCTIONS
def ink():
    """Text colour for chart labels, readable in light and dark mode."""
    try:
        return "#E8EAED" if st.context.theme.type == "dark" else "#31333F"
    except Exception:
        return "#31333F"


def accent():
    """Theme green (same values as the --theme primaryColor run options), for the one highlight in a chart."""
    try:
        return "#3DBE74" if st.context.theme.type == "dark" else "#1E8C4E"
    except Exception:
        return "#1E8C4E"


NEUTRAL = "#8A8F98"   # grey for chart marks that are not the highlight; readable in light and dark mode


def show_chart(chart):
    try:
        st.altair_chart(chart, width="stretch")
    except TypeError:
        st.altair_chart(chart, use_container_width=True)


def show_table(df, **kw):
    try:
        st.dataframe(df, width="stretch", hide_index=True, **kw)
    except TypeError:
        st.dataframe(df, use_container_width=True, hide_index=True, **kw)


def card(height=None, key=None):
    kw = {"border": True}
    if height is not None:
        kw["height"] = height
    if key is not None:
        kw["key"] = key
    try:
        return st.container(**kw)
    except TypeError:
        return st.container(border=True)


def name(f):
    return META[f][0]


def label(f):
    return f"{META[f][0]} ({META[f][1]})"


def fmt(f, v):
    return f"{v:.{META[f][3]}f}"


def model_key(n):
    n = str(n).lower()
    for key in ["XGBoost", "Random Forest", "Linear Regression"]:
        if n.startswith(key.lower()):
            return key
    return str(n)


LEGEND = alt.Legend(title=None, orient="top")


LINE_COLOUR = "#E69F00"     # amber: trend / reference lines
POINT_COLOUR = "#56B4E9"    # sky blue: data points
# Only two colours are set, for charts with two layers, so lines and points are clearly different in light and
# dark mode (a colour-blind-safe pair). Single-layer charts keep Streamlit's default colour.


def layer_color(line_name, points_name):
    return alt.Color("Layer:N", legend=LEGEND,
                     scale=alt.Scale(domain=[line_name, points_name], range=[LINE_COLOUR, POINT_COLOUR]))


# ============================================================================ 4. LOAD MODEL AND DATA
@st.cache_resource
def load_model(path):
    return joblib.load(path)


@st.cache_data
def load_csv(path):
    p = Path(path)
    return pd.read_csv(p) if p.exists() else None


model, MODEL_ERROR = None, None
if not MODEL_PATH.exists():
    MODEL_ERROR = (f"The trained XGBoost model could not be found at `{MODEL_PATH}`. "
                   "Run notebook 03 to create it, then restart the app.")
else:
    try:
        model = load_model(str(MODEL_PATH))
        trained_on = list(getattr(model, "feature_names_in_", []))
        if trained_on and trained_on != FEATURES:   # never silently reorder or rename features
            MODEL_ERROR = f"The model expects {trained_on}, but the app is set to {FEATURES}. Update FEATURES to match."
            model = None
    except Exception as e:
        MODEL_ERROR = f"The model file could not be loaded ({type(e).__name__}: {e})."

train = load_csv(str(DATA_DIR / "train.csv"))
test = load_csv(str(DATA_DIR / "test.csv"))
segments = load_csv(str(DATA_DIR / "segments.csv"))
results = load_csv(str(RESULTS_PATH))

if train is None:
    st.error("`data/processed/train.csv` was not found. Run notebook 02 first; the input ranges come from it.",
             icon=":material/error:")
    st.stop()

data = segments if segments is not None else (pd.concat([train, test], ignore_index=True) if test is not None else train)
N_TRIPS = data["trip_id"].nunique() if "trip_id" in data else None
MEDIAN_KWH, MEAN_KWH = float(data[TARGET].median()), float(data[TARGET].mean())

if results is not None:
    results = results.assign(Key=results["Model"].map(model_key))
    RES = results.set_index("Key")
else:
    RES = None


def metric(m, col):
    if RES is None or m not in RES.index or col not in RES.columns:
        return None
    return float(RES.loc[m, col])


TEST_R2, TEST_MAE = metric(FINAL_MODEL, "R2"), metric(FINAL_MODEL, "MAE")

# Input ranges from the training data: controls = 1st–99th percentile; "near the edge" = outside 5th–95th
SLIDER, EDGE, DEFAULTS = {}, {}, {}
for f in FEATURES:
    step = META[f][2]
    lo = round(float(np.floor(train[f].quantile(0.01) / step) * step), 2)
    hi = round(float(np.ceil(train[f].quantile(0.99) / step) * step), 2)
    SLIDER[f] = (lo, hi)
    EDGE[f] = (float(train[f].quantile(0.05)), float(train[f].quantile(0.95)))
    DEFAULTS[f] = round(float(np.clip(round(train[f].median() / step) * step, lo, hi)), 2)


def predict(inputs):
    """Prediction in kWh/km. Only the 6 model features are passed, in training order."""
    return float(model.predict(pd.DataFrame([{f: inputs[f] for f in FEATURES}])[FEATURES])[0])


for f in FEATURES:
    st.session_state.setdefault(f"in_{f}", DEFAULTS[f])
st.session_state.setdefault("distance", 100.0)
st.session_state.setdefault("result", None)


def reset_inputs():
    for f in FEATURES:
        st.session_state[f"in_{f}"] = DEFAULTS[f]
    st.session_state.distance = 100.0
    st.session_state.result = None


# ============================================================================ 5. PAGE: OVERVIEW
def page_overview():
    st.title("Electric Vehicle Energy Consumption Prediction")
    st.caption("A machine-learning model for predicting EV energy consumption using driving and environmental data.")

    k = st.columns(4, gap="medium")
    cards = [
        ("Dataset (segments)", f"{len(data):,}",
         "Real-world trips cut into road segments of about 1 km; each segment is one record."),
        ("Typical Energy (kWh/km)", f"{MEDIAN_KWH:.3f}",
         f"Median of all segments. The median is used because it is less sensitive to extreme observations "
         f"(e.g. cold-start segments). Mean = {MEAN_KWH:.3f} kWh/km."),
        ("Selected Model", "XGBoost", "Selected on cross-validation results. See Model Performance."),
        ("Test R²", f"{TEST_R2:.3f}" if TEST_R2 is not None else "not available",
         "Share of the variation in energy consumption explained on unseen test trips (1 = perfect)."
         if TEST_R2 is not None else f"{RESULTS_PATH.name} not found (run notebook 03)."),
    ]
    notes = [f"from {N_TRIPS} trips" if N_TRIPS else "", "median of all segments", "of 3 models compared", "on unseen test trips"]
    for col, (lab, val, hlp), note in zip(k, cards, notes):
        with col, card(140):
            st.metric(lab, val, help=hlp)
            st.caption(note)

    left, right = st.columns([3, 2], gap="medium")
    with left, card():
        st.markdown("**Energy Consumption Distribution**",
                    help="Number of road segments at each energy-consumption level (actual dataset).")
        view = data[data[TARGET].between(-0.3, 0.6)]
        hist = alt.Chart(view).mark_bar(color=NEUTRAL).encode(
            x=alt.X(f"{TARGET}:Q", bin=alt.Bin(maxbins=40, extent=[-0.3, 0.6]), title="Energy Consumption (kWh/km)"),
            y=alt.Y("count():Q", title="Number of Segments"),
            tooltip=[alt.Tooltip("count():Q", title="Segments")])
        median_rule = alt.Chart(pd.DataFrame({"m": [MEDIAN_KWH]})).mark_rule(
            color=accent(), strokeWidth=2.5).encode(
            x="m:Q", tooltip=[alt.Tooltip("m:Q", title="Median (kWh/km)", format=".3f")])
        show_chart((hist + median_rule).properties(height=300))
        st.caption(f"Median {MEDIAN_KWH:.3f} kWh/km (green line). Negative values are associated with regenerative braking. "
                   f"Axis shown from −0.3 to 0.6 kWh/km ({len(data) - len(view)} extreme segments not drawn).")
    with right:
        with card():
            st.markdown("##### Project Objective")
            st.markdown("To develop and evaluate a machine-learning model that predicts electric vehicle energy "
                        "consumption based on driving behaviour and environmental conditions.")
        with card():
            st.markdown("##### Context")
            st.markdown("**Dataset:** TUM BMW i3 real-world driving data  \n"
                        "**Methodology:** CRISP-DM  \n"
                        "**Models:** Linear Regression · Random Forest · XGBoost")


# ============================================================================ 6. PAGE: PREDICT
def page_predict():
    st.title("Predict Energy Consumption")
    st.caption("Enter the driving and environmental conditions to estimate the EV's energy consumption.")
    if model is None:
        st.error(MODEL_ERROR, icon=":material/error:")
        return

    left, right = st.columns([5, 6], gap="large")
    with left, card():
        def slider(f):
            lo, hi = SLIDER[f]
            st.slider(label(f), lo, hi, step=META[f][2], key=f"in_{f}",
                      help=f"{META[f][4]} Range from the training data: {fmt(f, lo)} to {fmt(f, hi)} {META[f][1]}.")

        st.markdown("##### Driving Behaviour")
        for f in DRIVING:
            slider(f)
        st.markdown("##### Environmental Conditions")
        for f in ENVIRONMENT:
            slider(f)

        st.markdown("##### Trip Information")
        st.number_input("Trip Distance (km)", 0.1, 1000.0, step=1.0, format="%.1f", key="distance",
                        help="Used only to calculate trip energy after the prediction.")
        st.caption("Not an ML input.")

        st.markdown("##### Vehicle Information")
        st.markdown(f"**Vehicle:** {VEHICLE}  \n**Usable battery capacity:** {USABLE_KWH} kWh\\*")
        st.caption("Not an ML input. Fixed (not editable).  \n\\* Usable capacity based on secondary BMW i3 "
                   "specification data. The TUM dataset identifies the vehicle as a BMW i3 60 Ah but does not "
                   "specify capacity in kWh.")

        b1, b2 = st.columns([3, 1])
        try:
            clicked = b1.button("Predict Energy Consumption", type="primary", icon=":material/bolt:")
        except TypeError:   # older Streamlit without the icon argument
            clicked = b1.button("Predict Energy Consumption", type="primary")
        b2.button("Reset", on_click=reset_inputs)

    inputs = {f: float(st.session_state[f"in_{f}"]) for f in FEATURES}
    if clicked:
        st.session_state.result = dict(pred=predict(inputs), inputs=inputs, distance=float(st.session_state.distance))

    with right:
        r = st.session_state.result
        if r is None:
            with card():
                st.info("Enter the driving and environmental conditions, then click **Predict Energy Consumption** "
                        "to see the result.", icon=":material/touch_app:")
            return
        pred, inp, dist = r["pred"], r["inputs"], r["distance"]

        near_edge = [name(f) for f in FEATURES if not EDGE[f][0] <= inp[f] <= EDGE[f][1]]
        if near_edge:
            st.warning(f"**{', '.join(near_edge)}:** this input is near the edge of the training-data range. "
                       "Predictions may be less reliable.", icon=":material/warning:")

        with card(key="hero_result"):
            st.metric("Predicted Energy Consumption", f"{pred:.3f} kWh/km",
                      help="Output of the XGBoost model for the six inputs on the left.")
            if TEST_MAE is not None:
                st.caption(f"Model typical error (test MAE): {TEST_MAE:.3f} kWh/km")

        c1, c2 = st.columns(2, gap="medium")
        with c1, card(115):
            st.metric("Energy per 100 km", f"{pred * 100:.1f} kWh", help="Predicted kWh/km × 100.")
        with c2, card(115):
            st.metric("Estimated Trip Energy", f"{pred * dist:.1f} kWh",
                      help=f"Predicted kWh/km × trip distance ({dist:.1f} km).")

        with card():
            soc = inp["soc_start_pct"]
            remaining = USABLE_KWH * soc / 100
            if pred > 0:
                st.metric("Estimated Range Under These Conditions", f"{remaining / pred:,.0f} km",
                          help=f"Remaining usable energy = {USABLE_KWH} kWh × {soc:.0f}% = {remaining:.1f} kWh. "
                               f"Estimated range = {remaining:.1f} kWh ÷ {pred:.3f} kWh/km.")
                st.caption("Derived from the predicted consumption and remaining battery energy (capacity × SOC). "
                           "Assumes the selected conditions stay approximately constant. Not a validated real-world "
                           "range prediction.  \nFor this calculation, SOC is assumed to represent the percentage of "
                           "usable battery capacity remaining.")
            else:
                st.metric("Estimated Range Under These Conditions", "Not applicable")
                st.caption("A non-positive energy-consumption prediction is not suitable for this range calculation. "
                           "It may be associated with regenerative-braking conditions (e.g. downhill).")


# ============================================================================ 7. PAGE: FACTOR INSIGHTS
def zoom_window():
    """Vertical-axis window for the scatter charts: 1st–99th percentile of energy use, so the trend shape is visible."""
    lo = float(np.floor(data[TARGET].quantile(0.01) * 20) / 20)
    hi = float(np.ceil(data[TARGET].quantile(0.99) * 20) / 20)
    return lo, hi


def relation_chart(f, title, insight):
    """Scatter of the real data (faint background) plus a smoothed trend line (the main message).
    The vertical axis is zoomed (see zoom_window); the zoom note is shown once at the top of the page.
    The written finding sits inside the same card, under its chart."""
    lo, hi = zoom_window()
    view = data[data[TARGET].between(lo, hi)]
    with card():
        st.markdown(f"**{title}**", help="Each dot is one road segment; the line is the overall trend (LOESS smoothing).")
        pts = alt.Chart(view).transform_calculate(Layer="'Road segments'").mark_circle(size=12, opacity=0.45).encode(
            x=alt.X(f"{f}:Q", title=label(f)),
            y=alt.Y(f"{TARGET}:Q", title="Energy Consumption (kWh/km)", scale=alt.Scale(domain=[lo, hi])),
            color=layer_color("Trend (LOESS)", "Road segments"),
            tooltip=[alt.Tooltip(f"{f}:Q", title=label(f), format=".2f"),
                     alt.Tooltip(f"{TARGET}:Q", title="kWh/km", format=".3f")])
        trend = (alt.Chart(data).transform_loess(f, TARGET, bandwidth=0.4)
                 .transform_calculate(Layer="'Trend (LOESS)'")
                 .mark_line(strokeWidth=4).encode(x=f"{f}:Q", y=f"{TARGET}:Q",
                                                  color=layer_color("Trend (LOESS)", "Road segments")))
        show_chart((pts + trend).properties(height=280))
        st.caption(insight)


def page_factors():
    st.title("Factor Insights")
    st.caption("Which driving and environmental factors are associated with energy consumption in the observed data, "
               "and which inputs matter most to the model.")
    lo, hi = zoom_window()
    n_out = int((~data[TARGET].between(lo, hi)).sum())
    st.caption(f"Scatter charts: vertical axis zoomed to {lo:.2f}–{hi:.2f} kWh/km (98% of segments); "
               f"{n_out} extreme segments are outside this window but included in the trend line.")

    b = data.assign(band=pd.cut(data["avg_speed_kmh"], [0, 20, 40, 60, 80, 100, 120, np.inf], right=False,
                                labels=["0–20", "20–40", "40–60", "60–80", "80–100", "100–120", "120+"]))
    med = b.groupby("band", observed=True)[TARGET].agg(["median", "count"])
    med = med[med["count"] >= 5]
    speed_note = (f"In the observed data, the lowest median consumption is at {med['median'].idxmin()} km/h "
                  f"({med['median'].min():.3f} kWh/km); very low and very high speeds are associated with higher consumption.")
    rho_t = data["ambient_temp_c"].corr(data[TARGET], method="spearman")
    temp_note = (f"{'Lower' if rho_t < 0 else 'Higher'} temperatures are associated with higher energy consumption "
                 f"in the observed data (Spearman ρ = {rho_t:+.2f}).")
    rho_a = data["avg_pos_accel_ms2"].corr(data[TARGET], method="spearman")
    accel_note = (f"{'Stronger' if rho_a > 0 else 'Gentler'} acceleration is associated with higher energy consumption "
                  f"in the observed data (Spearman ρ = {rho_a:+.2f}).")

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        relation_chart("avg_speed_kmh", "Energy vs. Average Speed", speed_note)
    with c2:
        relation_chart("ambient_temp_c", "Energy vs. Ambient Temperature", temp_note)
    c3, c4 = st.columns(2, gap="medium")
    with c3:
        relation_chart("avg_pos_accel_ms2", "Energy vs. Acceleration", accel_note)
    with c4:
        with card():
            if model is None or not hasattr(model, "feature_importances_"):
                st.info("Feature importance needs the trained XGBoost model.", icon=":material/info:")
            else:
                imp = pd.DataFrame({"Feature": [name(f) for f in FEATURES], "Importance": model.feature_importances_})
                imp["Importance"] /= imp["Importance"].sum()
                imp = imp.sort_values("Importance", ascending=False).reset_index(drop=True)
                st.markdown("**XGBoost Feature Importance**",
                            help="Built-in importance of the trained XGBoost model, scaled to 100%. It shows how much "
                                 "the model relies on each input, not cause and effect.")
                base = alt.Chart(imp).encode(
                    y=alt.Y("Feature:N", sort=imp["Feature"].tolist(), title=None, axis=alt.Axis(labelLimit=220)),
                    x=alt.X("Importance:Q", title="Importance (%)", axis=alt.Axis(format="%"),
                            scale=alt.Scale(domain=[0, float(imp["Importance"].max()) * 1.2])))
                top = imp["Feature"].iloc[0]
                bars = base.mark_bar(cornerRadiusEnd=3, height=20).encode(
                    color=alt.condition(alt.datum.Feature == top, alt.value(accent()), alt.value(NEUTRAL)),
                    tooltip=["Feature:N", alt.Tooltip("Importance:Q", format=".1%")])
                text = base.mark_text(align="left", dx=4, fontSize=12, color=ink()).encode(
                    text=alt.Text("Importance:Q", format=".1%"))
                show_chart((bars + text).properties(height=310))
                st.caption(f"{imp.iloc[0]['Feature']} contributes most to the model's predictions, followed by "
                           f"{imp.iloc[1]['Feature'].lower()} and {imp.iloc[2]['Feature'].lower()}.")


# ============================================================================ 8. PAGE: MODEL PERFORMANCE
LIMITATIONS = [
    "One vehicle and climate context: BMW i3 (60 Ah), Munich.",
    "No wind data was available.",
    "Traffic is only indirectly represented, through variables such as speed variation.",
    "Predictions are estimates.",
    "Reliability may decrease near or outside the training-data range.",
    "Battery capacity in kWh comes from a secondary specification source, not the dataset.",
    "The range calculation assumes approximately constant conditions.",
    "The estimated range has not been validated against measured real-world range.",
]


def page_performance():
    st.title("Model Performance")
    st.caption("Comparison of the three models and evaluation of the selected model (XGBoost) on unseen test trips.")

    with card():
        st.markdown("##### Model Comparison")
        if results is None:
            st.warning(f"`{RESULTS_PATH.name}` was not found in the outputs folder. Run notebook 03.",
                       icon=":material/warning:")
        else:
            tbl = results[["Model", "MAE", "RMSE", "R2"]].copy()
            tbl["Model"] = np.where(results["Key"] == FINAL_MODEL, tbl["Model"] + " (selected)", tbl["Model"])
            tbl["CV RMSE (mean ± std)"] = results["Key"].map(
                lambda m: f"{CV_RMSE[m][0]:.4f} ± {CV_RMSE[m][1]:.4f}" if m in CV_RMSE else "not available")
            tbl = tbl.rename(columns={"MAE": "Test MAE (kWh/km)", "RMSE": "Test RMSE (kWh/km)", "R2": "Test R²"})
            styled = (tbl.style.format({"Test MAE (kWh/km)": "{:.4f}", "Test RMSE (kWh/km)": "{:.4f}", "Test R²": "{:.3f}"})
                      .apply(lambda row: ["font-weight:700" if "(selected)" in row["Model"] else "" for _ in row], axis=1))
            show_table(styled)
            st.caption("Test metrics are on unseen test trips. CV RMSE = 5-fold GroupKFold cross-validation on the "
                       "training set, grouped by trip. Lower MAE/RMSE and higher R² are better.")

    if model is None:
        st.error(MODEL_ERROR, icon=":material/error:")
    elif test is None:
        st.warning("`data/processed/test.csv` was not found, so the plots cannot be drawn.", icon=":material/warning:")
    else:
        d = test[FEATURES + [TARGET]].copy()
        d["Predicted"] = model.predict(d[FEATURES])
        d["Residual"] = d[TARGET] - d["Predicted"]
        lo = float(min(d[TARGET].min(), d["Predicted"].min())) - 0.02
        hi = float(max(d[TARGET].max(), d["Predicted"].max())) + 0.02
        c1, c2 = st.columns(2, gap="medium")
        with c1, card():
            st.markdown("**Actual vs. Predicted (XGBoost, test set)**",
                        help="Each dot is one test segment. Points close to the dashed line are accurate.")
            pts = alt.Chart(d).transform_calculate(Layer="'Test segments'").mark_circle(size=24, opacity=0.7).encode(
                x=alt.X(f"{TARGET}:Q", title="Actual Energy Consumption (kWh/km)", scale=alt.Scale(domain=[lo, hi])),
                y=alt.Y("Predicted:Q", title="Predicted Energy Consumption (kWh/km)", scale=alt.Scale(domain=[lo, hi])),
                color=layer_color("Perfect prediction (y = x)", "Test segments"),
                tooltip=[alt.Tooltip(f"{TARGET}:Q", title="Actual (kWh/km)", format=".3f"),
                         alt.Tooltip("Predicted:Q", title="Predicted (kWh/km)", format=".3f")])
            ref = alt.Chart(pd.DataFrame({"x": [lo, hi], "y": [lo, hi], "Layer": ["Perfect prediction (y = x)"] * 2})
                            ).mark_line(strokeDash=[6, 4], strokeWidth=2).encode(
                x="x:Q", y="y:Q", color=layer_color("Perfect prediction (y = x)", "Test segments"))
            show_chart((pts + ref).properties(height=300))
        with c2, card():
            st.markdown("**Residual Plot (XGBoost, test set)**",
                        help="Residual = actual − predicted. Points spread around zero mean no strong systematic bias.")
            pts = alt.Chart(d).transform_calculate(Layer="'Test segments'").mark_circle(size=24, opacity=0.7).encode(
                x=alt.X("Predicted:Q", title="Predicted Energy Consumption (kWh/km)"),
                y=alt.Y("Residual:Q", title="Residual (kWh/km)"),
                color=layer_color("Zero error", "Test segments"),
                tooltip=[alt.Tooltip("Predicted:Q", title="Predicted (kWh/km)", format=".3f"),
                         alt.Tooltip("Residual:Q", title="Residual (kWh/km)", format="+.3f")])
            zero = alt.Chart(pd.DataFrame({"y": [0], "Layer": ["Zero error"]})).mark_rule(
                strokeDash=[6, 4], strokeWidth=2).encode(y="y:Q", color=layer_color("Zero error", "Test segments"))
            show_chart((pts + zero).properties(height=300))
            st.caption(f"Mean residual: {d['Residual'].mean():+.3f} kWh/km.")

    if results is not None:
        with card():
            st.markdown("##### Why XGBoost?")
            st.markdown(why_xgboost())

    with st.expander("Limitations", icon=":material/report:"):
        st.markdown("\n".join(f"- {x}" for x in LIMITATIONS))


def why_xgboost():
    """Objective statement built from the actual numbers (no subjective judgement)."""
    parts = []
    if CV_RMSE and min(CV_RMSE, key=lambda m: CV_RMSE[m][0]) == FINAL_MODEL:
        parts.append("XGBoost was selected based on the lowest cross-validation RMSE.")
    else:
        parts.append("XGBoost is configured as the selected model; see the CV RMSE column for the cross-validation comparison.")
    best_rmse = results.loc[results["RMSE"].idxmin(), "Key"] == FINAL_MODEL
    best_r2 = results.loc[results["R2"].idxmax(), "Key"] == FINAL_MODEL
    if best_rmse and best_r2:
        parts.append("It also achieved the lowest test RMSE and highest test R².")
    elif best_rmse:
        parts.append("It also achieved the lowest test RMSE.")
    elif best_r2:
        parts.append("It also achieved the highest test R².")
    mae_best = results.loc[results["MAE"].idxmin(), "Key"]
    if mae_best != FINAL_MODEL and metric(FINAL_MODEL, "MAE") is not None:
        diff = metric(FINAL_MODEL, "MAE") - metric(mae_best, "MAE")
        parts.append(f"{mae_best} achieved a slightly lower test MAE by {diff:.4f} kWh/km.")
    return " ".join(parts)


# ============================================================================ 9. NAVIGATION + SIDEBAR
pages = [
    st.Page(page_overview, title="Overview", icon=":material/home:", default=True),
    st.Page(page_predict, title="Predict", icon=":material/bolt:", url_path="predict"),
    st.Page(page_factors, title="Factor Insights", icon=":material/bar_chart:", url_path="factors"),
    st.Page(page_performance, title="Model Performance", icon=":material/smart_toy:", url_path="performance"),
]
try:
    nav = st.navigation(pages, position="hidden")
    custom_menu = True
except TypeError:
    nav = st.navigation(pages)
    custom_menu = False

with st.sidebar:
    st.markdown("### :material/bolt: EV Energy Consumption")
    st.caption("Driving & environmental data")
    if custom_menu:
        st.divider()
        for pg in pages:
            if pg.title == nav.title:   # current page: highlighted in green
                try:
                    with st.container(key="active_page"):
                        st.page_link(pg, label=pg.title, icon=pg.icon)
                except TypeError:
                    st.page_link(pg, label=f"**{pg.title}**", icon=pg.icon)
            else:
                st.page_link(pg, label=pg.title, icon=pg.icon)

nav.run()
