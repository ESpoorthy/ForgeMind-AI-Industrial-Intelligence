"""ForgeMind AI | Recorded equipment experiments."""
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.metrics import classification_report, f1_score, mean_absolute_error

from engine.measured import TARGETS, evaluate

# ── page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ForgeMind AI",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── ForgeMind Enterprise V3 visual system ────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

/* ── Reset & base ── */
html, body, [data-testid="stAppViewContainer"],
[data-testid="stMain"], .main .block-container {
    background: #0f0f11 !important;
    color: #e2e2e5 !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
}
.block-container { padding: 2rem 2.5rem 4rem !important; max-width: 1400px !important; }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: #0f0f11 !important;
    border-right: 1px solid #1e1e24 !important;
}
[data-testid="stSidebar"] .block-container { padding: 1.5rem 1.2rem !important; }

/* ── Sidebar text ── */
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] .stSelectbox label,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span { color: #9898a6 !important; font-size: 0.78rem !important; }

/* ── Tabs ── */
[data-testid="stTabs"] [role="tablist"] {
    border-bottom: 1px solid #1e1e24 !important;
    gap: 0 !important;
    background: transparent !important;
}
[data-testid="stTabs"] button[role="tab"] {
    color: #6b6b7b !important;
    font-size: 0.78rem !important;
    font-weight: 500 !important;
    letter-spacing: 0.01em !important;
    padding: 8px 16px !important;
    border-radius: 0 !important;
    border-bottom: 2px solid transparent !important;
    background: transparent !important;
    transition: color .15s;
}
[data-testid="stTabs"] button[role="tab"]:hover { color: #e2e2e5 !important; }
[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
    color: #e2e2e5 !important;
    border-bottom: 2px solid #7c5cfc !important;
    background: transparent !important;
}

/* ── Stat cards ── */
.stat-card {
    background: #13131a;
    border: 1px solid #1e1e24;
    border-radius: 8px;
    padding: 16px 18px;
    position: relative;
    overflow: hidden;
}
.stat-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 1px;
    background: linear-gradient(90deg, transparent, #7c5cfc44, transparent);
}
.stat-val  { font-size: 1.75rem; font-weight: 700; line-height: 1; margin: 0; letter-spacing: -0.02em; }
.stat-lbl  { font-size: 0.72rem; font-weight: 500; color: #6b6b7b;
             text-transform: uppercase; letter-spacing: 0.08em; margin-top: 6px; }
.stat-sub  { font-size: 0.7rem; color: #4a4a5a; margin-top: 3px; }

/* ── Section labels ── */
.section-label {
    font-size: 0.7rem; font-weight: 600; color: #6b6b7b;
    text-transform: uppercase; letter-spacing: 0.1em;
    margin-bottom: 12px; padding-bottom: 8px;
    border-bottom: 1px solid #1e1e24;
}

/* ── Alert rows ── */
.alert-row {
    display: flex; align-items: flex-start; gap: 14px;
    padding: 12px 14px; border-radius: 6px;
    border: 1px solid #1e1e24;
    background: #13131a;
    margin-bottom: 6px;
    transition: border-color .15s;
}
.alert-row:hover { border-color: #2e2e3a; }
.alert-dot {
    width: 7px; height: 7px; border-radius: 50%;
    margin-top: 5px; flex-shrink: 0;
}
.alert-machine  { font-size: 0.82rem; font-weight: 600; color: #e2e2e5; }
.alert-meta     { font-size: 0.72rem; color: #6b6b7b; margin-top: 2px; }
.alert-rec      { font-size: 0.75rem; color: #9898a6; margin-top: 5px; line-height: 1.45; }
.alert-badge {
    font-size: 0.65rem; font-weight: 600; padding: 2px 7px;
    border-radius: 4px; white-space: nowrap; align-self: flex-start;
    flex-shrink: 0;
}

/* ── Priority colours ── */
.dot-critical { background: #e5534b; }
.dot-high     { background: #cc8833; }
.dot-medium   { background: #ae8b2e; }
.dot-low      { background: #3fb950; }
.badge-critical { background: #2d1212; color: #e5534b; border: 1px solid #3d1a1a; }
.badge-high     { background: #2b1900; color: #cc8833; border: 1px solid #3d2600; }
.badge-medium   { background: #282000; color: #ae8b2e; border: 1px solid #3a2f00; }
.badge-low      { background: #0d2018; color: #3fb950; border: 1px solid #1a3526; }

/* ── Divider ── */
hr { border: none; border-top: 1px solid #1e1e24 !important; margin: 1.2rem 0 !important; }

/* ── Metric widgets ── */
[data-testid="stMetric"] {
    background: #13131a;
    border: 1px solid #1e1e24;
    border-radius: 8px;
    padding: 12px 14px !important;
}
[data-testid="stMetricLabel"]  { font-size: 0.7rem !important; color: #6b6b7b !important; }
[data-testid="stMetricValue"]  { font-size: 1.15rem !important; font-weight: 600 !important; color: #e2e2e5 !important; }
[data-testid="stMetricDelta"]  { font-size: 0.7rem !important; }

/* ── Buttons ── */
.stButton > button, .stDownloadButton > button {
    background: #7c5cfc !important;
    color: #fff !important; border: none !important;
    border-radius: 6px !important; font-size: 0.78rem !important;
    font-weight: 500 !important; padding: 8px 16px !important;
    letter-spacing: 0.01em !important;
    transition: background .15s !important;
}
.stButton > button:hover, .stDownloadButton > button:hover {
    background: #6a4de0 !important;
}

/* ── Selects / sliders ── */
[data-testid="stMultiSelect"] > div > div,
[data-testid="stSelectbox"] > div > div {
    background: #13131a !important;
    border: 1px solid #1e1e24 !important;
    border-radius: 6px !important;
    color: #e2e2e5 !important;
    font-size: 0.78rem !important;
}
[data-testid="stSlider"] div[data-baseweb="slider"] div { background: #7c5cfc !important; }

/* ── Dataframe ── */
[data-testid="stDataFrame"] {
    border: 1px solid #1e1e24 !important;
    border-radius: 8px !important;
    overflow: hidden !important;
}
[data-testid="stDataFrame"] table { background: #13131a !important; }
[data-testid="stDataFrame"] th {
    background: #13131a !important;
    color: #6b6b7b !important;
    font-size: 0.7rem !important;
    font-weight: 600 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.06em !important;
    border-bottom: 1px solid #1e1e24 !important;
}
[data-testid="stDataFrame"] td { color: #c8c8d0 !important; font-size: 0.78rem !important; }

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: #0f0f11; }
::-webkit-scrollbar-thumb { background: #2a2a35; border-radius: 3px; }

/* Enterprise V3: restrained cyan / sapphire / violet on layered midnight surfaces. */
html, body, [data-testid="stAppViewContainer"], [data-testid="stMain"], .main .block-container {
    background: radial-gradient(ellipse at 84% 0%,rgba(34,211,238,.09),transparent 30%),
                radial-gradient(ellipse at 10% 12%,rgba(139,92,246,.08),transparent 29%),
                #080e1d !important;
    color:#f8fafc !important; font-family:Inter,-apple-system,BlinkMacSystemFont,sans-serif !important;
}
.block-container{max-width:1580px!important;padding:1.55rem 2rem 3.5rem!important}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#0c1427,#080e1d)!important;border-right:1px solid #1d2943!important}
[data-testid="stTabs"] [role="tablist"]{gap:6px!important;border-bottom:1px solid #23304c!important;padding-bottom:8px!important}
[data-testid="stTabs"] button[role="tab"]{border:1px solid transparent!important;border-radius:9px!important;padding:9px 14px!important;color:#a8b8d0!important;font-weight:600!important}
[data-testid="stTabs"] button[role="tab"][aria-selected="true"]{color:#a5f3fc!important;border:1px solid #235063!important;background:linear-gradient(125deg,rgba(34,211,238,.14),rgba(59,130,246,.12),rgba(139,92,246,.12))!important}
.stat-card{background:linear-gradient(145deg,#16213a,#111a30)!important;border:1px solid #283653!important;border-radius:16px!important;padding:18px 20px!important;box-shadow:0 12px 32px rgba(0,0,0,.18)}
.stat-card::before{height:2px!important;background:linear-gradient(90deg,transparent,#22d3ee,#3b82f6,#8b5cf6,transparent)!important}
.stat-val{font:600 1.7rem 'IBM Plex Mono',monospace!important;color:#f8fafc!important;letter-spacing:-.04em!important}
.stat-lbl{font:600 .72rem Inter,sans-serif!important;color:#a8b8d0!important;letter-spacing:.07em!important}
.stat-sub{color:#889ab6!important;font-size:.76rem!important}
.section-label{font:600 1rem Inter,sans-serif!important;color:#e7edfb!important;text-transform:none!important;letter-spacing:-.01em!important;border-color:#26334f!important}
.alert-row{border-color:#283653!important;background:linear-gradient(120deg,#151f36,#111a2e)!important;border-radius:13px!important}
[data-testid="stMetric"]{background:linear-gradient(145deg,#18243d,#111a30)!important;border:1px solid #283653!important;border-radius:13px!important}
.stButton>button,.stDownloadButton>button{background:linear-gradient(115deg,#22d3ee,#3b82f6 60%,#8b5cf6)!important;border:0!important;border-radius:10px!important;color:#050811!important;font-weight:700!important;box-shadow:0 8px 24px rgba(59,130,246,.2)}
[data-testid="stSelectbox"]>div>div,[data-testid="stMultiSelect"]>div>div{background:#131d33!important;border:1px solid #2b3957!important;border-radius:10px!important}
[data-testid="stDataFrame"]{border:1px solid #283653!important;border-radius:13px!important;overflow:hidden!important}
hr{border-top-color:#25324d!important}
</style>
""", unsafe_allow_html=True)

# ── Chart theme ──────────────────────────────────────────────────────────────
BG      = "#080e1d"
PAPER   = "#131d33"
GRID    = "#26334f"
TICK    = "#a8b8d0"
ACCENT  = "#22d3ee"
RED     = "#fb7185"
ORANGE  = "#fbbf24"
YELLOW  = "#fbbf24"
GREEN   = "#34d399"
BLUE    = "#3b82f6"
VIOLET  = "#8b5cf6"

def _theme(fig, height=360, margin=None):
    m = margin or dict(l=16, r=16, t=36, b=16)
    fig.update_layout(
        paper_bgcolor=PAPER, plot_bgcolor=BG,
        font=dict(family="Inter, sans-serif", color=TICK, size=12),
        height=height, margin=m,
        legend=dict(bgcolor=PAPER, bordercolor=GRID, borderwidth=1,
                    font=dict(size=10, color=TICK)),
        title_font=dict(size=15, color="#e7edfb", family="Inter, sans-serif"),
        coloraxis_colorbar=dict(tickfont=dict(color=TICK), title_font=dict(color=TICK)),
    )
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID,
                     tickfont=dict(size=10), linecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID,
                     tickfont=dict(size=10), linecolor=GRID)
    return fig

# ── Helpers ──────────────────────────────────────────────────────────────────
def stat(col, val, label, color=None, sub=""):
    c = color or "#e2e2e5"
    col.markdown(
        f"<div class='stat-card'>"
        f"<p class='stat-val' style='color:{c}'>{val}</p>"
        f"<p class='stat-lbl'>{label}</p>"
        f"{'<p class=stat-sub>'+sub+'</p>' if sub else ''}"
        f"</div>", unsafe_allow_html=True)

def section(title):
    st.markdown(f"<p class='section-label'>{title}</p>", unsafe_allow_html=True)


@st.cache_data(max_entries=6)
def predictions(name, target):
    return evaluate(name, target)


sources = {"pump": "SKAB · Pump valves", "hydraulic": "ZeMA · Hydraulics",
           "bearings": "PRONOSTIA · Bearings"}
with st.sidebar:
    st.markdown("""<div class='fm-brand'><div class='fm-brand-mark'>F</div>
    <div><div class='fm-brand-name'>FORGEMIND AI</div>
    <div class='fm-brand-sub'>MEASURED INTELLIGENCE · V3</div></div></div>""", unsafe_allow_html=True)
    name = st.selectbox("Measured dataset", list(sources), format_func=sources.get)
    target = st.selectbox("Model target", list(TARGETS[name]), format_func=TARGETS[name].get)
    st.caption("Historical test rig measurements. All metrics use validation data. "
               "The test partition remains reserved.")
    st.caption("Random forest · 150 trees · fixed seed 42")

try:
    with st.spinner("Evaluating measured data…"):
        val, features, n_train = predictions(name, target)
except (OSError, ValueError, KeyError) as exc:
    st.error(f"Measured data unavailable. Check data/measured and SHA256SUMS. {exc}")
    st.stop()

st.markdown("<div class='fm-eyebrow'>EXPERIMENTAL DATASET · VALIDATION PARTITION</div>", unsafe_allow_html=True)
st.title(TARGETS[name][target])
regression = name == "bearings"
actual, predicted = val[target], val.prediction
score = (f"{mean_absolute_error(actual, predicted):,.0f} s" if regression
         else f"{f1_score(actual, predicted, average='macro'):.3f}")
a, b, c, d = st.columns(4)
stat(a, f"{n_train:,}", "Training rows")
stat(b, f"{len(val):,}", "Validation rows")
stat(c, len(features), "Model inputs")
stat(d, score, "Mean absolute error" if regression else "Macro F1", BLUE)
st.caption({
    "pump": "0 = normal, 1 = annotated anomaly. A valve disturbance does not establish a breakdown.",
    "hydraulic": "Each point summarises a complete 60-second cycle. "
                 "Cycles are grouped by component condition for evaluation.",
    "bearings": "Accelerated test on Bearing1_2. Seconds refer to the nominal interval until "
                "the last recorded snapshot. Factory service life is unknown."
}[name])
if name == "hydraulic":
    st.caption({"cooler_pct": "100 optimal · 20 reduced · 3 near failure",
                "valve_pct": "100 optimal · 90 slight lag · 80 severe lag · 73 near failure",
                "leakage_grade": "0 none · 1 weak · 2 severe",
                "accumulator_bar": "130 optimal · 115 reduced · 100 severely reduced · 90 near failure"}[target])

signals, review, export = st.tabs(["Measurements", "Prediction review", "Export"])
with signals:
    view = val.copy()
    x = {"pump": "timestamp", "hydraulic": "cycle_id", "bearings": "snapshot"}[name]
    if name == "pump":
        run = st.selectbox("Validation run", val.run_id.unique())
        view = val.loc[val.run_id == run].copy()
        view[x] = pd.to_datetime(view[x])
        st.caption("Recorded timestamps. Gaps longer than a second are flagged in the export.")
    channel = st.selectbox("Sensor feature", features, index=2 if regression else 0)
    section("Measured signal · recorded samples")
    fig = px.line(view, x=x, y=channel, markers=True,
                  color_discrete_sequence=[ACCENT], render_mode="webgl")
    fig.update_traces(line=dict(width=2), marker=dict(size=4), name="Measured")
    fig.update_layout(xaxis_title=x.replace("_", " ").title(), yaxis_title=channel.replace("_", " ").title(),
                      showlegend=False, hovermode="x unified")
    st.plotly_chart(_theme(fig, height=360), use_container_width=True)

    section("Reference and model prediction · validation only")
    fig = px.line(view, x=x, y=[target, "prediction"], markers=True,
                  color_discrete_sequence=[BLUE, VIOLET], render_mode="webgl")
    fig.update_traces(line=dict(width=1.8), marker=dict(size=3))
    fig.update_layout(xaxis_title=x.replace("_", " ").title(), yaxis_title=TARGETS[name][target],
                      legend_title_text="", hovermode="x unified")
    st.plotly_chart(_theme(fig, height=360), use_container_width=True)
with review:
    detail = val.copy()
    if regression:
        detail["absolute_error_s"] = (actual - predicted).abs()
        detail = detail.sort_values("absolute_error_s", ascending=False)
        st.caption("Largest absolute errors first. Only one bearing is in validation.")
    else:
        section("Scores by class")
        report = classification_report(actual, predicted, output_dict=True, zero_division=0)
        st.dataframe(pd.DataFrame({k:v for k,v in report.items() if isinstance(v, dict)}).T)
        detail = detail.loc[actual != predicted]
        section(f"{len(detail):,} misclassified observations")
    st.dataframe(detail[["prediction"] + list(val.columns.drop("prediction")) +
                        (["absolute_error_s"] if regression else [])], hide_index=True)
with export:
    st.caption("Includes all validation observations for the selected target, with source labels and predictions.")
    st.download_button("Download validation CSV", val.to_csv(index=False),
                       f"{name}_{target}_validation.csv", "text/csv")
    st.dataframe(val, hide_index=True)
