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


sources = {"pump": "SKAB · Pump systems", "hydraulic": "ZeMA · Hydraulic systems", "bearings": "PRONOSTIA · Bearing1_2"}
groups = {"WORKSPACE":["Command Centre","Equipment Explorer","Sensor Analytics","Alerts and Anomalies"],"PREDICTIVE INTELLIGENCE":["Failure and Fault Analysis","Bearing Life Analysis","Prediction Review","Model Performance"],"DATA AND REPORTING":["Dataset Explorer","Data Quality","Reports and Exports","Data Provenance"],"PREFERENCES":["Appearance","Model Settings","Application Settings"]}
with st.sidebar:
    st.markdown("""<div class='fm-brand'><div class='fm-brand-mark'>F</div><div><div class='fm-brand-name'>FORGEMIND AI</div><div class='fm-brand-sub'>ENTERPRISE INTELLIGENCE · V4</div></div></div>""", unsafe_allow_html=True)
    icons={"Command Centre":"◈","Equipment Explorer":"◉","Sensor Analytics":"⌁","Alerts and Anomalies":"◎","Failure and Fault Analysis":"◇","Bearing Life Analysis":"◌","Prediction Review":"↗","Model Performance":"▥","Dataset Explorer":"▤","Data Quality":"✓","Reports and Exports":"⇩","Data Provenance":"⌘","Appearance":"◐","Model Settings":"⚙","Application Settings":"☷"}
    page=st.session_state.get("active_page","Command Centre")
    for group, options in groups.items():
        st.markdown(f"<div class='fm-nav-group'>{group}</div>",unsafe_allow_html=True)
        for option in options:
            if st.button(f"{icons[option]}   {option}",key=f"nav_{option}",use_container_width=True,type="primary" if page==option else "secondary"):
                page=option
    st.session_state.active_page=page
    st.markdown("<hr>",unsafe_allow_html=True)
    name=st.selectbox("Measured dataset",list(sources),format_func=sources.get)
    target=st.selectbox("Prediction target",list(TARGETS[name]),format_func=TARGETS[name].get)
    st.caption("Historical experiment · validation metrics · test partition reserved")
    if st.button("Re-run evaluation",use_container_width=True): predictions.clear();st.rerun()
    if st.button("Reset analysis controls",use_container_width=True):
        for key in ("distribution_feature","scatter_x","scatter_y","alert_filter","review_run"):
            st.session_state.pop(key,None)
        st.session_state.active_page="Command Centre"
        st.rerun()
    st.caption("Random forest · 150 trees · fixed seed 42")

theme_default=str(st.query_params.get("theme","dark")).capitalize()
if theme_default not in {"Light","Dark","System"}: theme_default="Dark"
theme=st.selectbox("Appearance · Light / Dark / System",["Light","Dark","System"],index=["Light","Dark","System"].index(theme_default),key="v4_theme")
st.query_params["theme"]=theme.lower()
light=theme=="Light" or (theme=="System" and st.context.theme.type=="light")
PALETTE=("#F4F7FC","#FFFFFF","#111827","#475569","#D9E2F0","#6D28D9","#1D4ED8","#0E7490") if light else ("#060B19","#131F38","#F8FAFC","#A8B8D0","#26334F","#A78BFA","#3B82F6","#06D6F7")
BG,PAPER,INK,TICK,GRID,VIOLET,BLUE,ACCENT=PALETTE
st.markdown(f"""<style>@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=Plus+Jakarta+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
html,body,[data-testid=stAppViewContainer],[data-testid=stMain],.main .block-container{{background:radial-gradient(ellipse at 80% 0%,{VIOLET}18,transparent 28%),radial-gradient(ellipse at 18% 8%,{ACCENT}12,transparent 30%),{BG}!important;color:{INK}!important;font-family:'Plus Jakarta Sans',Inter,sans-serif!important}}h1,h2,h3{{font-family:'Space Grotesk',sans-serif!important}}[data-testid=stSidebar]{{background:linear-gradient(180deg,{PAPER},{BG})!important;border-right:1px solid {GRID}!important}}[data-testid=stSidebar] .fm-nav-group{{font-size:.65rem;font-weight:700;letter-spacing:.12em;color:{TICK};margin:1.1rem .5rem .35rem}}[data-testid=stSidebar] .stButton button{{text-align:left!important;justify-content:flex-start!important;padding:.5rem .65rem!important;margin:.08rem 0!important;box-shadow:none!important;font-size:.77rem!important;transition:all .18s ease!important}}[data-testid=stSidebar] .stButton button[kind=secondary]{{background:transparent!important;color:{TICK}!important;border:1px solid transparent!important}}[data-testid=stSidebar] .stButton button[kind=secondary]:hover{{background:{PAPER}!important;border-color:{GRID}!important;color:{INK}!important;transform:translateX(2px)}}[data-testid=stSidebar] .stButton button[kind=primary]{{background:linear-gradient(105deg,{BLUE}44,{VIOLET}45)!important;color:{INK}!important;border:1px solid {VIOLET}88!important;box-shadow:inset 3px 0 {ACCENT}!important}}.stat-card{{background:{PAPER}!important;border:1px solid {GRID}!important;border-radius:16px!important}}.stat-val{{font-family:'IBM Plex Mono',monospace!important;color:{INK}!important}}.stat-lbl,.stat-sub,.section-label{{color:{TICK}!important}}[data-testid=stMetric]{{background:{PAPER}!important;border:1px solid {GRID}!important}}[data-testid=stMetricLabel]{{color:{TICK}!important}}[data-testid=stMetricValue]{{color:{INK}!important}}[data-testid=stSelectbox]>div>div,[data-testid=stMultiSelect]>div>div,[data-baseweb=select]>div{{background:{PAPER}!important;border-color:{GRID}!important;color:{INK}!important}}[data-baseweb=popover],[data-baseweb=menu],[role=listbox]{{background:{PAPER}!important;color:{INK}!important;border-color:{GRID}!important}}[role=option]{{color:{INK}!important}}[data-testid=stDataFrame]{{border-color:{GRID}!important}}[data-testid=stDataFrame] table,[data-testid=stDataFrame] th{{background:{PAPER}!important;color:{INK}!important;border-color:{GRID}!important}}[data-testid=stDataFrame] td{{color:{INK}!important}}.stButton>button,.stDownloadButton>button{{background:linear-gradient(115deg,{ACCENT},{BLUE} 60%,{VIOLET})!important;border:0!important;border-radius:10px!important;color:#fff!important;font-weight:700!important}}button:focus-visible,input:focus-visible,[tabindex]:focus-visible{{outline:3px solid {ACCENT}!important;outline-offset:2px!important}}::-webkit-scrollbar-track{{background:{BG}}}::-webkit-scrollbar-thumb{{background:{GRID}}}@media(max-width:768px){{.block-container{{padding:.8rem!important}}}}@media(prefers-reduced-motion:reduce){{*,*::before,*::after{{animation-duration:.01ms!important;transition-duration:.01ms!important}}}}</style>""",unsafe_allow_html=True)

try:
    with st.spinner("Evaluating measured data…"):
        from engine.measured import load
        full, data_features = load(name)
        val, features, n_train = predictions(name, target)
except (OSError, ValueError, KeyError) as exc:
    st.error(f"Measured data unavailable. Check data/measured and SHA256SUMS. {exc}")
    st.stop()

st.markdown(f"<div class='fm-eyebrow'>MEASURED EXPERIMENT · {sources[name].upper()} · VALIDATION</div>", unsafe_allow_html=True)
titles={"Command Centre":"Industrial intelligence","Equipment Explorer":sources[name],"Sensor Analytics":"Sensor analytics","Alerts and Anomalies":"Recorded annotations and model disagreements","Failure and Fault Analysis":"Failure and fault analysis","Bearing Life Analysis":"Bearing life analysis","Prediction Review":"Prediction review","Model Performance":"Model performance","Dataset Explorer":"Dataset explorer","Data Quality":"Data quality","Reports and Exports":"Reports and exports","Data Provenance":"Data provenance","Appearance":"Appearance","Model Settings":"Model settings","Application Settings":"Application settings"}
st.title(titles[page])
st.caption(f"{TARGETS[name][target]} · historical measurements · validation outputs; test partition remains reserved")
regression = name == "bearings"
actual, predicted = val[target], val.prediction
score = (f"{mean_absolute_error(actual, predicted):,.0f} s" if regression
         else f"{f1_score(actual, predicted, average='macro'):.3f}")
a, b, c, d, e = st.columns(5)
stat(a,f"{len(full):,}","Measured rows",BLUE)
stat(b,f"{n_train:,}","Training rows")
stat(c,f"{len(val):,}","Validation rows")
stat(d,len(features),"Sensor features")
stat(e,score,"MAE" if regression else "Macro F1",VIOLET)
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

if page == "Appearance":
    st.subheader("Theme preference")
    st.write(f"Current theme: **{theme}**. The choice is stored in the URL and persists across refreshes.")
    st.caption("System follows your browser theme. Dark and light use separately tuned surface and contrast palettes.")
    st.stop()
if page == "Model Settings":
    st.subheader("Evaluation configuration")
    st.write(f"Dataset: **{sources[name]}** · target: **{TARGETS[name][target]}**")
    st.code("RandomForest · 150 estimators · random_state=42 · independent training and validation partitions")
    st.warning("The repository evaluation uses a fixed configuration. No control here changes the model silently.")
    st.stop()
if page == "Application Settings":
    st.subheader("Application and data safeguards")
    st.success("Measured dataset integrity and feature schema passed the existing loader checks.")
    st.write("Validation outputs are shown separately. The reserved test partition is not used for these metrics.")
    st.stop()
if page == "Dataset Explorer":
    st.subheader("Measured observations by partition")
    partitions=st.multiselect("Partitions",sorted(full.split.unique()),default=sorted(full.split.unique()))
    data=full.loc[full.split.isin(partitions)]
    st.dataframe(data,hide_index=True,width="stretch",height=560)
    st.download_button("Download selected measured rows",data.to_csv(index=False),f"{name}_measured.csv","text/csv")
    st.stop()
if page == "Data Quality":
    st.subheader("Integrity and schema checks")
    st.success("SHA256, schema, null, finite-feature and partition checks passed inside engine.measured.load().")
    st.dataframe(pd.DataFrame({"Partition":full.split.value_counts().index,"Rows":full.split.value_counts().values}),hide_index=True)
    st.dataframe(pd.DataFrame({"Feature":features,"Type":[str(full[f].dtype) for f in features]}),hide_index=True,width="stretch")
    st.stop()
if page == "Data Provenance":
    st.subheader(sources[name])
    st.write({"pump":"SKAB measured pump-valve experiment. The anomaly field is an annotation; a disturbance does not prove breakdown.","hydraulic":"ZeMA measured hydraulic test bench. Rows represent complete 60-second cycles.","bearings":"PRONOSTIA Bearing1_2 accelerated degradation experiment. The target is time to final recorded snapshot, not factory service life."}[name])
    st.code("engine/measured.py → SHA256 validation → schema validation → train split → validation predictions")
    st.stop()
if page == "Equipment Explorer":
    st.subheader("Equipment experiment profile")
    st.write({"pump":"Pump valve rig · recorded timestamps · annotated anomalies","hydraulic":"Hydraulic test bench · complete 60-second cycles","bearings":"PRONOSTIA Bearing1_2 · accelerated bearing test"}[name])
    st.dataframe(pd.DataFrame({"Measured feature":features,"Data type":[str(full[f].dtype) for f in features]}),hide_index=True,width="stretch")
    st.caption("Choose a different measured experiment in the sidebar to inspect its sensors and supported prediction targets.")
    st.stop()
if page == "Reports and Exports":
    st.caption("Exports include only measured validation rows and predictions for the selected target.")
    st.download_button("Download validation CSV",val.to_csv(index=False),f"{name}_{target}_validation.csv","text/csv",use_container_width=True)
    st.dataframe(val.head(150),hide_index=True,width="stretch")
    st.stop()
if page == "Bearing Life Analysis" and name != "bearings":
    st.warning("Select PRONOSTIA Bearing1_2 in the sidebar. Pump or hydraulic values are not displayed as bearing life.")
    st.stop()

# Route-specific analysis views. Every chart below is built from the selected measured dataset.
if page == "Sensor Analytics":
    st.subheader("Measured sensor relationships")
    numeric = full.loc[full.split == "train", features].select_dtypes(include="number")
    left, right = st.columns([1.15, .85])
    with left:
        section("Training-partition correlation")
        corr = numeric.corr()
        fig = px.imshow(corr, text_auto=".2f", zmin=-1, zmax=1, color_continuous_scale=[[0, BLUE],[.5, PAPER],[1, ACCENT]])
        st.plotly_chart(_theme(fig, height=460), width="stretch", config={"displaylogo":False,"scrollZoom":True})
    with right:
        section("Feature distribution")
        feature = st.selectbox("Measured feature", features, key="distribution_feature")
        fig = px.histogram(numeric, x=feature, nbins=36, color_discrete_sequence=[ACCENT], marginal="box")
        st.plotly_chart(_theme(fig, height=350), width="stretch", config={"displaylogo":False})
        x_feature = st.selectbox("X sensor", features, index=0, key="scatter_x")
        y_feature = st.selectbox("Y sensor", features, index=min(1,len(features)-1), key="scatter_y")
        fig = px.scatter(numeric, x=x_feature, y=y_feature, opacity=.55, color_discrete_sequence=[VIOLET], render_mode="webgl")
        st.plotly_chart(_theme(fig, height=330), width="stretch", config={"displaylogo":False,"scrollZoom":True})
    st.caption("Correlation and distributions use measured training rows only. No interpolation is applied.")
    st.stop()

if page == "Alerts and Anomalies":
    st.subheader("Annotation and prediction review")
    if regression:
        st.info("This bearing experiment has a continuous time-to-final-snapshot target, not anomaly annotations. Choose a classification target to inspect labeled alerts.")
        st.stop()
    alert_filter = st.selectbox("Show", ["All validation observations", "Annotated anomalies", "Model disagreements", "Correctly identified anomalies"], key="alert_filter")
    detail = val.copy()
    if alert_filter == "Annotated anomalies": detail = detail.loc[detail[target] == 1]
    elif alert_filter == "Model disagreements": detail = detail.loc[detail[target] != detail.prediction]
    elif alert_filter == "Correctly identified anomalies": detail = detail.loc[(detail[target] == 1) & (detail.prediction == 1)]
    st.metric("Rows in review", f"{len(detail):,}")
    if not detail.empty:
        pick = st.selectbox("Inspect observation", detail.index.tolist(), format_func=lambda i: f"row {i} · reference {detail.loc[i,target]} · model {detail.loc[i,'prediction']}")
        row = detail.loc[pick]
        st.json({"observation": int(pick), "reference_annotation": int(row[target]), "model_prediction": int(row.prediction), **{f: float(row[f]) for f in features}})
        st.dataframe(detail, hide_index=True, width="stretch")
        st.download_button("Export this review", detail.to_csv(index=False), f"{name}_{target}_alert_review.csv", "text/csv")
    else: st.info("No validation observations match this filter.")
    st.caption("An annotated anomaly is a dataset label; it does not establish a physical failure.")
    st.stop()

if page in {"Failure and Fault Analysis", "Model Performance"}:
    st.subheader("Validation diagnostics")
    if regression:
        diag = val.copy(); diag["residual_s"] = diag.prediction - diag[target]
        left, right = st.columns(2)
        with left:
            section("Actual versus predicted · seconds")
            fig = px.scatter(diag, x=target, y="prediction", color_discrete_sequence=[ACCENT], render_mode="webgl")
            lo = min(diag[target].min(),diag.prediction.min()); hi=max(diag[target].max(),diag.prediction.max())
            fig.add_shape(type="line",x0=lo,y0=lo,x1=hi,y1=hi,line=dict(color=VIOLET,dash="dash"))
            st.plotly_chart(_theme(fig), width="stretch", config={"displaylogo":False,"scrollZoom":True})
        with right:
            section("Residual distribution")
            fig = px.histogram(diag, x="residual_s", nbins=40, color_discrete_sequence=[BLUE])
            st.plotly_chart(_theme(fig), width="stretch", config={"displaylogo":False})
        st.caption("PRONOSTIA Bearing1_2 accelerated experiment; this is not a commercial service-life estimate.")
    else:
        report = classification_report(actual, predicted, output_dict=True, zero_division=0)
        labels = sorted(set(actual.tolist()) | set(predicted.tolist()))
        left, right = st.columns([.85,1.15])
        with left:
            section("Confusion matrix · validation")
            from sklearn.metrics import confusion_matrix
            matrix = confusion_matrix(actual, predicted, labels=labels)
            fig = px.imshow(matrix, text_auto=True, x=[str(x) for x in labels], y=[str(x) for x in labels], color_continuous_scale=[[0,PAPER],[1,ACCENT]])
            fig.update_layout(xaxis_title="Predicted",yaxis_title="Annotated")
            st.plotly_chart(_theme(fig, height=380), width="stretch", config={"displaylogo":False})
        with right:
            section("Precision · recall · F1 by class")
            rows = [{"Class":k,"Precision":v["precision"],"Recall":v["recall"],"F1":v["f1-score"]} for k,v in report.items() if isinstance(v,dict) and "precision" in v]
            scores = pd.DataFrame(rows).melt(id_vars="Class",var_name="Measure",value_name="Score")
            fig = px.bar(scores,x="Class",y="Score",color="Measure",barmode="group",color_discrete_sequence=[ACCENT,BLUE,VIOLET])
            st.plotly_chart(_theme(fig, height=380), width="stretch", config={"displaylogo":False})
        st.dataframe(pd.DataFrame(report).T, width="stretch")
    st.stop()

if page == "Prediction Review":
    st.subheader("Reference labels and model output")
    st.caption("Validation partition only. The reserved test partition is never used for these displays.")
    signals, review, export = st.tabs(["Measured signal", "Errors", "Export"] )
    with signals:
        x = {"pump":"timestamp","hydraulic":"cycle_id","bearings":"snapshot"}[name]
        view = val.copy()
        if name == "pump":
            run = st.selectbox("Validation run", val.run_id.unique(), key="review_run")
            view = val.loc[val.run_id == run].copy(); view[x] = pd.to_datetime(view[x])
        fig = px.line(view, x=x, y=[target,"prediction"], markers=True, color_discrete_sequence=[BLUE,VIOLET], render_mode="webgl")
        fig.update_layout(hovermode="x unified",yaxis_title=TARGETS[name][target])
        st.plotly_chart(_theme(fig, height=440), width="stretch", config={"displaylogo":False,"scrollZoom":True})
    with review:
        if regression:
            detail=val.copy(); detail["absolute_error_s"]=(actual-predicted).abs(); detail=detail.sort_values("absolute_error_s",ascending=False)
        else: detail=val.loc[actual != predicted]
        st.dataframe(detail, hide_index=True, width="stretch")
    with export:
        st.download_button("Download validation CSV",val.to_csv(index=False),f"{name}_{target}_validation.csv","text/csv")
    st.stop()

if page == "Bearing Life Analysis" and name == "bearings":
    st.subheader("Bearing1_2 degradation experiment")
    st.caption("Accelerated PRONOSTIA test. Model target is seconds until the final recorded snapshot in this experiment; it does not imply factory service life.")
    x="snapshot"
    fig=px.line(val,x=x,y=[target,"prediction"],markers=True,color_discrete_sequence=[BLUE,VIOLET],render_mode="webgl")
    fig.update_layout(hovermode="x unified",yaxis_title="Nominal seconds to final recorded snapshot")
    st.plotly_chart(_theme(fig,height=460),width="stretch",config={"displaylogo":False,"scrollZoom":True})
    errors=val.copy();errors["absolute_error_s"]=(actual-predicted).abs(); st.dataframe(errors.sort_values("absolute_error_s",ascending=False),hide_index=True,width="stretch")
    st.stop()

if page == "Command Centre":
    st.markdown("### Operations overview")
    st.caption("A verified view of recorded experiments and validation results. This workspace contains historical measurements, not live telemetry.")
    left, right = st.columns([1.65,.85], gap="large")
    with left:
        section("Measured signal timeline")
        x={"pump":"timestamp","hydraulic":"cycle_id","bearings":"snapshot"}[name]
        view=val.copy()
        if name=="pump":
            run=st.selectbox("Validation run",val.run_id.unique(),key="command_run")
            view=val.loc[val.run_id==run].copy();view[x]=pd.to_datetime(view[x])
        channel=st.selectbox("Sensor channel",features,key="command_channel")
        fig=px.area(view,x=x,y=channel,color_discrete_sequence=[ACCENT],markers=True)
        accent_rgb=tuple(int(ACCENT[i:i+2],16) for i in (1,3,5))
        fig.update_traces(line=dict(width=1.7),fillcolor=f"rgba({accent_rgb[0]},{accent_rgb[1]},{accent_rgb[2]},.18)")
        fig.update_layout(hovermode="x unified",yaxis_title=channel.replace("_"," "),xaxis_title="Recorded time" if name=="pump" else x.replace("_"," ").title())
        st.plotly_chart(_theme(fig,height=390),width="stretch",config={"displaylogo":False,"scrollZoom":True,"toImageButtonOptions":{"format":"png","filename":f"{name}_{channel}_measured"}})
    with right:
        section("Selected experiment")
        st.markdown(f"**{sources[name]}**  \n{len(full):,} rows · {len(features)} measured input features")
        st.markdown(f"**Target**  \n{TARGETS[name][target]}")
        if regression: st.info("Continuous experimental target · regression diagnostics available under Model Performance.")
        else:
            annotated=int((val[target]==1).sum()); disagreements=int((val[target]!=val.prediction).sum())
            st.metric("Annotated validation events",f"{annotated:,}")
            st.metric("Model disagreements",f"{disagreements:,}")
            st.caption("Annotations are labels from the source experiment, not confirmed equipment failures.")
        parts=full.split.value_counts().reindex(["train","validation","test"],fill_value=0).rename_axis("Partition").reset_index(name="Rows")
        st.plotly_chart(_theme(px.bar(parts,x="Partition",y="Rows",color="Partition",color_discrete_sequence=[ACCENT,BLUE,VIOLET]),height=220),width="stretch",config={"displayModeBar":False})
    st.divider()
    section("Reference and prediction · validation only")
    chart_data=val.copy(); chart_x={"pump":"timestamp","hydraulic":"cycle_id","bearings":"snapshot"}[name]
    if name=="pump": chart_data[chart_x]=pd.to_datetime(chart_data[chart_x])
    compare=px.line(chart_data,x=chart_x,y=[target,"prediction"],color_discrete_sequence=[BLUE,VIOLET],render_mode="webgl")
    compare.update_layout(hovermode="x unified",yaxis_title=TARGETS[name][target])
    st.plotly_chart(_theme(compare,height=350),width="stretch",config={"displaylogo":False,"scrollZoom":True})
    st.stop()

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
    st.plotly_chart(_theme(fig, height=360), width="stretch")

    section("Reference and model prediction · validation only")
    fig = px.line(view, x=x, y=[target, "prediction"], markers=True,
                  color_discrete_sequence=[BLUE, VIOLET], render_mode="webgl")
    fig.update_traces(line=dict(width=1.8), marker=dict(size=3))
    fig.update_layout(xaxis_title=x.replace("_", " ").title(), yaxis_title=TARGETS[name][target],
                      legend_title_text="", hovermode="x unified")
    st.plotly_chart(_theme(fig, height=360), width="stretch")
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
