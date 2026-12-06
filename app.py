"""
Impact of AI on the Job Market — DEV (Data Exploration & Visualization) Mini-Project
====================================================================================

Single-file Streamlit dashboard. Each tab maps to one syllabus unit:

    Unit 1 — EDA, data types & measurement scales
    Unit 2 — Transformation & preprocessing (dedup, missing data, replacing values, binning)
             + a live view of exactly which rows / cells / columns each step changed
    Unit 3 — Descriptive statistics, groupby, cross-tabs, correlation, time series
    Unit 4 — Proportions, distributions, multiple distributions, associations & uncertainty

Data sources (sidebar):
    - Built-in demo dataset (250 rows, deterministic, with intentional imperfections)
    - ai_job_impact.csv — offered automatically if it sits in the same folder as app.py
    - Any uploaded .csv

Run (any of these work):
    python app.py                 (also VS Code's Run button — the file relaunches itself)
    streamlit run app.py

Install (use the same Python that VS Code uses):
    python -m pip install --no-cache-dir streamlit pandas numpy scipy plotly
"""

import io
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy import stats

# ──────────────────────────────────────────────────────────────────────────────
# Self-launcher: `python app.py` (VS Code's Run button) starts a Streamlit server
# for this file, in light mode, exactly like `streamlit run app.py`.
# ──────────────────────────────────────────────────────────────────────────────
# Colour story: orange = pay before AI, blue = after AI; green/amber/rose = unchanged/modified/replaced
INDIGO = "#2F6BFF"          # blue (kept under its old name so every chart picks it up)
CORAL = "#FF7A45"           # orange
INK = "#141A2E"
PAGE_BG = "#F3F5FA"
if __name__ == "__main__":
    try:
        from streamlit import runtime
        _inside_streamlit = runtime.exists()
    except Exception:
        _inside_streamlit = True
    if not _inside_streamlit:
        from streamlit.web import cli as stcli
        os.chdir(os.path.dirname(os.path.abspath(__file__)))
        sys.argv = ["streamlit", "run", os.path.abspath(__file__),
                    "--theme.base=light", f"--theme.primaryColor={INDIGO}",
                    f"--theme.backgroundColor={PAGE_BG}", "--theme.secondaryBackgroundColor=#E9EDF7",
                    f"--theme.textColor={INK}"]
        sys.exit(stcli.main())

# ──────────────────────────────────────────────────────────────────────────────
# Compatibility helpers (new Streamlit + older versions bundled with Anaconda)
# ──────────────────────────────────────────────────────────────────────────────
ST_VERSION = tuple(int(x) for x in st.__version__.split(".")[:2] if x.isdigit())
STRETCH = {"width": "stretch"} if ST_VERSION >= (1, 50) else {"use_container_width": True}


def rerun():
    (getattr(st, "rerun", None) or st.experimental_rerun)()


def card(height=None):
    """Bordered container with an optional fixed height (graceful fallback on old versions)."""
    for kwargs in ({"border": True, "height": height} if height else {"border": True}, {"border": True}, {}):
        try:
            return st.container(**kwargs)
        except TypeError:
            continue


# Save a light-theme setting next to app.py so every later launch (including
# `streamlit run app.py` on older Streamlit versions) starts in light mode.
try:
    _cfg = Path(__file__).resolve().parent / ".streamlit" / "config.toml"
    _want = (f'[theme]\nbase = "light"\nprimaryColor = "{INDIGO}"\nbackgroundColor = "{PAGE_BG}"\n'
             f'secondaryBackgroundColor = "#E9EDF7"\ntextColor = "{INK}"\n')
    if not _cfg.exists() or _cfg.read_text(encoding="utf-8") != _want:
        _cfg.parent.mkdir(exist_ok=True)
        _cfg.write_text(_want, encoding="utf-8")
except Exception:
    pass

# Force light mode regardless of the computer/browser's dark-mode setting.
# Theme options are sent to the browser when a run starts, so set them once and rerun.
try:
    if (st._config.get_option("theme.base") != "light"
            or st._config.get_option("theme.primaryColor") != INDIGO):
        st._config.set_option("theme.base", "light")
        st._config.set_option("theme.primaryColor", INDIGO)
        st._config.set_option("theme.backgroundColor", PAGE_BG)
        st._config.set_option("theme.secondaryBackgroundColor", "#E9EDF7")
        st._config.set_option("theme.textColor", INK)
        rerun()
except Exception:
    pass

# ──────────────────────────────────────────────────────────────────────────────
# Page config, palette & CSS
# ──────────────────────────────────────────────────────────────────────────────
st.set_page_config(page_title="Impact of AI on Job Market - DEV Dashboard", layout="wide",
                   initial_sidebar_state="collapsed")

EMERALD, AMBER, ROSE, SLATE = "#1FB57A", "#FFB020", "#F43F5E", "#8A93A8"   # green, amber, rose, slate
PALETTE = [INDIGO, CORAL, "#8B5CF6", EMERALD, AMBER, "#F43F5E", "#14B8C4", "#EC4899"]
LEVEL_COLORS = {"Low": EMERALD, "Medium": AMBER, "High": INDIGO}
STATUS_COLORS = {"Unchanged": EMERALD, "Modified": AMBER, "Replaced": ROSE}

LEVEL_ORDER = ["Low", "Medium", "High"]
STATUS_ORDER = ["Unchanged", "Modified", "Replaced"]
TIER_LABELS = ["Entry (0-3 yrs)", "Mid (4-8 yrs)", "Senior (9+ yrs)"]

# Cell highlight colours used in the Unit 2 change view
HL_CHANGED, HL_ADDED, HL_MISSING = "#FEF3C7", "#DCFCE7", "#FEE2E2"

st.markdown(
    """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
      :root { --ink:#141A2E; --muted:#5E6782; --line:rgba(20,26,46,.08); --glass:rgba(255,255,255,.66);
              --glass-strong:rgba(255,255,255,.82); --blue:#2F6BFF; --orange:#FF7A45; --green:#1FB57A;
              --amber:#FFB020; --rose:#F43F5E; --violet:#8B5CF6; --yellow:#FFE45C;
              --shadow:0 10px 30px rgba(31,45,91,.08), 0 1px 2px rgba(31,45,91,.06);
              --font:'Plus Jakarta Sans', 'Segoe UI', sans-serif; }
      html, body, .stApp, .stApp p, .stApp label, .stApp li, .stApp input, .stApp textarea, .stApp button,
      .stApp h1, .stApp h2, .stApp h3, .stApp h4 { font-family: var(--font); }
      .stApp p, .stApp label, .stApp li { color: var(--ink); }

      /* colourful blurred backdrop (fixed, behind everything) */
      .stApp {
        background:
          radial-gradient(900px 620px at 6% -4%, rgba(116,156,255,.42), transparent 62%),
          radial-gradient(760px 560px at 98% 4%, rgba(255,166,120,.40), transparent 60%),
          radial-gradient(980px 700px at 52% 104%, rgba(255,222,80,.45), transparent 62%),
          radial-gradient(720px 520px at 88% 62%, rgba(110,224,182,.30), transparent 60%),
          radial-gradient(620px 480px at 18% 70%, rgba(196,160,255,.26), transparent 60%),
          #F3F5FA !important;
        background-attachment: fixed !important; color: var(--ink); }
      [data-testid="stAppViewContainer"], [data-testid="stMain"], section.main, .main .block-container,
      [data-testid="stHeader"], header[data-testid="stHeader"] { background: transparent !important; }
      section[data-testid="stSidebar"], [data-testid="collapsedControl"],
      [data-testid="stSidebarCollapsedControl"] { display: none !important; }
      .block-container { padding: 3.4rem 2.2rem 3rem; max-width: 1420px; }
      div[data-testid="stVerticalBlock"] { gap: 0.85rem; }
      hr { margin: 1.2rem 0 .9rem !important; border-color: rgba(20,26,46,.10) !important; }

      /* glass surfaces */
      .g-card, div[data-testid="stMetric"], div[data-testid="stPlotlyChart"],
      div[data-testid="stVerticalBlockBorderWrapper"], div[data-testid="stExpander"] details,
      div[data-testid="stDataFrame"], div[data-testid="stTable"] {
        background: var(--glass) !important; backdrop-filter: blur(18px) saturate(160%);
        -webkit-backdrop-filter: blur(18px) saturate(160%);
        border: 1px solid rgba(255,255,255,.85) !important; border-radius: 18px !important;
        box-shadow: var(--shadow); }
      div[data-testid="stPlotlyChart"] { padding: 8px 8px 4px; }
      div[data-testid="stDataFrame"] { padding: 6px; }
      div[data-testid="stExpander"] summary p { font-weight: 600; }
      .stCodeBlock, pre { border-radius: 14px !important; }

      /* top bar */
      .brand { display:flex; align-items:center; gap:10px; height:46px; font-weight:800; font-size:1.02rem;
               color: var(--ink); }
      .brand .mark { width:30px; height:30px; border-radius:10px;
               background: conic-gradient(from 210deg, #2F6BFF, #8B5CF6, #FF7A45, #FFE45C, #1FB57A, #2F6BFF);
               box-shadow: 0 4px 14px rgba(47,107,255,.35); }
      .brand small { display:block; font-weight:500; font-size:.74rem; color: var(--muted); margin-top:-2px; }

      /* pill navigation (the unit radio) */
      [role="radiogroup"][aria-label="Section"] { display:flex !important; flex-wrap: wrap; gap:4px;
          background: var(--glass-strong); border:1px solid rgba(255,255,255,.9); border-radius: 999px;
          padding: 5px; box-shadow: var(--shadow); width: fit-content; backdrop-filter: blur(14px); }
      [role="radiogroup"][aria-label="Section"] > * { margin:0 !important; border-radius:999px; }
      [role="radiogroup"][aria-label="Section"] label { margin:0 !important; padding: 7px 15px; border-radius:999px;
          cursor:pointer; }
      [role="radiogroup"][aria-label="Section"] label > div > div:first-child:not([data-testid]),
      [role="radiogroup"][aria-label="Section"] > label > div:first-child:not([data-testid]) { display:none; }
      [role="radiogroup"][aria-label="Section"] p { font-size:.86rem; font-weight:600; margin:0; color:#3A4260; }
      [role="radiogroup"][aria-label="Section"] > *:hover { background: rgba(47,107,255,.08); }
      [role="radiogroup"][aria-label="Section"] > *:has(input:checked) { background: #141A2E; }
      [role="radiogroup"][aria-label="Section"] > *:has(input:checked) p { color:#FFFFFF; }
      [role="radiogroup"][aria-label="Section"] > *:has(input:focus-visible) { outline:2px solid var(--blue);
          outline-offset:2px; }

      /* buttons */
      .stButton > button, .stDownloadButton > button { border-radius: 999px; font-weight: 700;
          border: 1px solid rgba(20,26,46,.12); background: var(--glass-strong); color: var(--ink); }
      .stApp button[kind="primary"] { background: #141A2E; border-color:#141A2E; }
      .stApp button[kind="primary"], .stApp button[kind="primary"] p { color:#FFFFFF !important; }
      .stApp button[kind="primary"]:hover { background: var(--blue); border-color: var(--blue); }
      .stApp button[kind="primary"]:disabled { background:#C9D0DE; border-color:#C9D0DE; }
      .stDownloadButton > button { background: var(--yellow) !important; border-color: #F5D53A !important;
          box-shadow: 0 6px 18px rgba(255,214,0,.35); }
      .stDownloadButton > button p { color: #141A2E !important; font-weight: 700; }
      .stDownloadButton > button:hover { background: #FFD92E !important; }

      /* page title row */
      .hello { display:flex; justify-content:space-between; align-items:flex-end; gap:24px; margin: 4px 0 2px; }
      .hello h1 { font-size: 2.1rem; font-weight: 800; letter-spacing: -0.02em; margin:0; padding:0; }
      .hello p { color: var(--muted); margin: 4px 0 0; font-size: .95rem; }
      .chips { display:flex; gap:8px; flex-wrap:wrap; }
      .chip { display:inline-flex; align-items:center; gap:6px; padding:5px 11px; border-radius:999px; font-size:.78rem;
              font-weight:700; background: var(--glass-strong); border:1px solid rgba(255,255,255,.9);
              box-shadow: var(--shadow); color:#3A4260; }
      .dot { width:8px; height:8px; border-radius:50%; display:inline-block; }

      /* generic glass card internals */
      .g-card { padding: 16px 18px; margin-bottom: 14px; }
      .g-card h4 { font-size: .95rem; font-weight: 700; margin: 0 0 2px; padding:0; }
      .g-card .sub { color: var(--muted); font-size: .78rem; margin-bottom: 10px; }
      .tag { display:inline-block; font-size:.7rem; font-weight:700; padding:2px 8px; border-radius:999px; }
      .tag.up { background:#DDF6EA; color:#11845A; } .tag.down { background:#FFE1E6; color:#C81E45; }
      .tag.warn { background:#FFF1D6; color:#A16207; } .tag.ok { background:#DDF6EA; color:#11845A; }
      .tag.blue { background:#E2EBFF; color:#1F4FD1; } .tag.grey { background:#ECEFF5; color:#5E6782; }

      /* KPI cards */
      .kpi .label { color: var(--muted); font-size:.8rem; font-weight:600; display:flex; justify-content:space-between; }
      .kpi .val { font-size: 1.85rem; font-weight: 800; letter-spacing:-0.02em; margin: 4px 0 2px;
                  font-variant-numeric: tabular-nums; display:flex; align-items:center; gap:8px; }
      .kpi .cap { color: var(--muted); font-size:.74rem; }
      .kpi svg { display:block; margin-top: 10px; }

      /* hero card */
      .hero2 { padding: 22px 24px; position: relative; overflow: hidden; }
      .hero2::after { content:""; position:absolute; right:-60px; top:-70px; width:260px; height:260px; border-radius:50%;
              background: radial-gradient(circle at 30% 30%, rgba(255,228,92,.85), rgba(255,122,69,.55) 45%,
              rgba(47,107,255,.35) 75%, transparent 76%); filter: blur(8px); opacity:.85; }
      .hero2 h2 { font-size: 1.6rem; font-weight: 800; letter-spacing:-0.02em; margin: 0 0 6px; padding: 0;
                  position: relative; z-index: 1; max-width: 22ch; }
      .hero2 p { color: var(--muted); font-size: .9rem; line-height: 1.55; margin: 0 0 14px; position:relative;
                 z-index:1; max-width: 52ch; }
      .meter2 { position:relative; z-index:1; }
      .meter2 .row { display:grid; grid-template-columns: 74px 1fr 84px; align-items:center; gap:10px;
                     margin: 7px 0; font-size:.82rem; font-weight:600; }
      .meter2 .track { height: 12px; border-radius: 999px; background: rgba(20,26,46,.07); overflow:hidden; }
      .meter2 .fill { height:100%; border-radius:999px; }
      .meter2 .amt { text-align:right; font-weight:800; font-variant-numeric: tabular-nums; }

      /* checklist */
      .check { display:flex; align-items:center; gap:10px; padding:7px 10px; border-radius:12px; font-size:.84rem;
               background: rgba(255,255,255,.55); margin-bottom:6px; border:1px solid rgba(20,26,46,.05); }
      .check .box { width:18px; height:18px; border-radius:6px; border:2px solid #C3CAD9; flex:none; }
      .check.done .box { background: var(--green); border-color: var(--green);
               box-shadow: inset 0 0 0 3px #FFFFFF; }
      .check.done span.t { color: var(--muted); text-decoration: line-through; }
      .progress { height:8px; border-radius:999px; background: rgba(20,26,46,.08); overflow:hidden; margin: 6px 0 12px; }
      .progress > div { height:100%; border-radius:999px; background: linear-gradient(90deg, #1FB57A, #2F6BFF); }

      /* gauge card list */
      .issue { display:flex; justify-content:space-between; align-items:center; font-size:.8rem; padding:6px 0;
               border-top:1px solid rgba(20,26,46,.07); }

      /* segmented bar */
      .seg { display:flex; gap:3px; margin: 10px 0 8px; }
      .seg i { flex:1; height: 30px; border-radius: 4px; display:block; }
      .seg-legend { display:flex; gap:16px; flex-wrap:wrap; font-size:.78rem; color: var(--muted); }
      .seg-top { display:flex; font-size:.8rem; font-weight:800; }

      /* table */
      table.g-table { width:100%; border-collapse: collapse; font-size:.8rem; border: 0 !important; }
      table.g-table th, table.g-table td { border-left: 0 !important; border-right: 0 !important;
          border-top: 0 !important; background: transparent !important; }
      table.g-table th { text-align:left; color: var(--muted); font-weight:600; padding: 6px 8px;
                         border-bottom:1px solid rgba(20,26,46,.08); }
      table.g-table td { padding: 8px; border-bottom:1px solid rgba(20,26,46,.05); font-variant-numeric: tabular-nums; }
      table.g-table tr:last-child td { border-bottom: 0; }

      /* unit banner */
      .unit-banner { padding: 18px 22px; display:flex; align-items:center; gap:18px; position:relative; overflow:hidden; }
      .unit-banner .num { font-size: 3rem; font-weight: 800; line-height: 1; letter-spacing:-0.04em;
                          background: var(--ug); -webkit-background-clip: text; background-clip: text; color: transparent; }
      .unit-banner h2 { font-size: 1.5rem; font-weight: 800; margin: 0; padding: 0; letter-spacing:-0.01em; }
      .unit-banner p { color: var(--muted); margin: 3px 0 0; font-size: .9rem; }
      .unit-banner::after { content:""; position:absolute; right:-40px; top:-60px; width:220px; height:220px;
                            border-radius:50%; background: var(--ug); opacity:.28; filter: blur(30px); }

      /* sections inside units */
      .section { font-size: 1.18rem; font-weight: 800; color: var(--ink); margin: 2px 0 2px; letter-spacing:-0.01em; }
      .section .num { display:inline-block; min-width: 40px; padding: 2px 9px; margin-right: 10px; border-radius: 999px;
                      font-size: .82rem; background: #141A2E; color: #FFFFFF; text-align:center; vertical-align: 3px; }
      .section-sub { color: var(--muted); font-size: .88rem; line-height: 1.5; margin-bottom: 8px; max-width: 100ch; }
      .note { color: var(--muted); font-size: .82rem; line-height: 1.45; margin: -2px 4px 6px; }

      /* metrics inside units */
      div[data-testid="stMetric"] { padding: 14px 18px; }
      div[data-testid="stMetricLabel"] p { color: var(--muted) !important; font-weight: 600; font-size: .82rem; }
      div[data-testid="stMetricValue"], div[data-testid="stMetricValue"] div { color: var(--ink) !important;
          font-weight: 800; letter-spacing: -0.02em; }

      /* Unit 2 step cards */
      .card-title { font-weight: 800; color: var(--ink); font-size: 1rem; }
      .card-desc { color: var(--muted); font-size: .84rem; line-height: 1.45; margin: 4px 0 8px; }
      .status { display:inline-block; font-size:.72rem; font-weight:700; padding:2px 9px; border-radius:999px;
                margin-left: 6px; vertical-align: 2px; }
      .status.todo { background:#FFF1D6; color:#A16207; }
      .status.done { background:#DDF6EA; color:#11845A; }
      .legend span { display:inline-block; padding:2px 10px; margin-right:8px; border-radius:8px; font-size:.8rem;
                     color: var(--ink); border:1px solid rgba(20,26,46,.08); }

      @media (max-width: 900px) {
        .block-container { padding: .8rem .9rem 2rem; }
        .hello { flex-direction: column; align-items: flex-start; }
        [role="radiogroup"][aria-label="Section"] { border-radius: 18px; }
      }
      @media (prefers-reduced-motion: reduce) { * { transition: none !important; } }
    </style>
    """,
    unsafe_allow_html=True,
)


def section(title, subtitle=""):
    """Consistent section heading used across all tabs."""
    num, _, rest = title.strip().partition(" ")
    head = (f'<span class="num">{num}</span>{rest.strip()}' if num.replace(".", "").isdigit() else title)
    st.markdown(f'<div class="section">{head}</div>'
                + (f'<div class="section-sub">{subtitle}</div>' if subtitle else ""), unsafe_allow_html=True)


AXIS = dict(showline=True, linewidth=1.6, linecolor="#1E293B", mirror=False,
            ticks="outside", tickwidth=1.4, tickcolor="#1E293B", ticklen=5,
            tickfont=dict(color="#0F172A", size=12),
            title_font=dict(color="#0F172A", size=13), zeroline=False)


def style_fig(fig, height=380):
    """One consistent look for every Plotly figure, with dark, clearly visible axes."""
    fig.update_layout(
        template="plotly_white",
        height=height,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=14, r=14, t=56, b=14),
        font=dict(color=INK, size=12, family="Plus Jakarta Sans, Segoe UI, sans-serif"),
        title=dict(font=dict(size=15, color=INK, family="Plus Jakarta Sans, Segoe UI, sans-serif"),
                   y=0.97, yanchor="top", x=0.01),
        legend=dict(orientation="v", yanchor="top", y=1.0, xanchor="left", x=1.01, title_text="",
                    font=dict(color="#0F172A", size=11), bgcolor="rgba(255,255,255,0)"),
    )
    fig.update_xaxes(**AXIS, showgrid=False)
    fig.update_yaxes(**AXIS, showgrid=True, gridcolor="rgba(20,26,46,.08)")
    return fig


def chart(fig, height=380, note=""):
    """Render a figure. theme=None stops Streamlit from overriding our colours (pale axes)."""
    try:
        st.plotly_chart(style_fig(fig, height), theme=None, **STRETCH)
    except TypeError:
        st.plotly_chart(style_fig(fig, height), **STRETCH)
    if note:
        st.markdown(f'<div class="note">{note}</div>', unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────────────────────
# Data: generator, imperfection injector, CSV loader
# ──────────────────────────────────────────────────────────────────────────────
def inject_imperfections(df: pd.DataFrame, seed: int = 7, n_dup=15, n_nan=20, n_bad=15) -> pd.DataFrame:
    """Add the 'dirty data' Unit 2 needs: missing values, inconsistent labels, exact duplicates.

    Order matters: NaNs and bad labels go in first, duplicates are appended last,
    so the duplicated rows are *exact* copies (pandas treats NaN == NaN for duplicated()).
    """
    rng = np.random.default_rng(seed)
    df = df.copy().reset_index(drop=True)

    # ~n_nan missing values spread over three columns (only those that exist)
    nan_cols = [c for c in ["Salary_After_AI", "Productivity_Change_Pct", "Education_Level"] if c in df.columns]
    if nan_cols:
        for c in nan_cols:  # integer columns can't hold NaN → upcast to float first
            if pd.api.types.is_integer_dtype(df[c]):
                df[c] = df[c].astype(float)
        for i, idx in enumerate(rng.choice(len(df), size=min(n_nan, len(df)), replace=False)):
            df.loc[idx, nan_cols[i % len(nan_cols)]] = np.nan

    # ~n_bad inconsistent text labels in AI_Adoption_Level
    if "AI_Adoption_Level" in df.columns:
        messy = {"High": ["high", "HIGH ", " High"], "Medium": ["Med", "medium", "Medium "], "Low": ["low ", "LOW", " low"]}
        for idx in rng.choice(len(df), size=min(n_bad, len(df)), replace=False):
            clean = str(df.at[idx, "AI_Adoption_Level"]).strip().title()
            if clean in messy:
                df.at[idx, "AI_Adoption_Level"] = rng.choice(messy[clean])

    # n_dup exact duplicate rows
    dup_idx = rng.choice(len(df), size=min(n_dup, len(df)), replace=False)
    df = pd.concat([df, df.iloc[dup_idx]], ignore_index=True)
    return df.sample(frac=1, random_state=seed).reset_index(drop=True)  # shuffle so dups aren't all at the end


@st.cache_data(max_entries=2, show_spinner=False)
def generate_dataset(n_rows: int = 250, seed: int = 42) -> pd.DataFrame:
    """Deterministic, realistic 250-row dataset (235 clean rows + 15 injected duplicates)."""
    rng = np.random.default_rng(seed)
    n = n_rows - 15

    roles = {
        "IT & Software": ["Software Engineer", "Data Analyst", "QA Tester", "DevOps Engineer"],
        "Healthcare": ["Nurse", "Medical Coder", "Radiologist", "Pharmacist"],
        "Finance": ["Accountant", "Financial Analyst", "Loan Officer", "Auditor"],
        "Manufacturing": ["Machine Operator", "Quality Inspector", "Production Planner", "Technician"],
        "Customer Support": ["Call Center Agent", "Support Specialist", "Chat Support Agent", "Team Lead"],
        "Education": ["Teacher", "Professor", "Tutor", "Administrator"],
    }
    # Industry-level characteristics: base salary, AI-adoption propensity, automation-risk propensity
    profile = {
        "IT & Software": (85000, 0.75, 0.35),
        "Healthcare": (70000, 0.45, 0.25),
        "Finance": (80000, 0.65, 0.50),
        "Manufacturing": (55000, 0.55, 0.70),
        "Customer Support": (40000, 0.70, 0.80),
        "Education": (52000, 0.35, 0.20),
    }

    industries = rng.choice(list(roles), size=n, p=[0.22, 0.17, 0.17, 0.16, 0.15, 0.13])
    job_role = np.array([rng.choice(roles[i]) for i in industries])
    year = rng.integers(2022, 2027, size=n)
    exp = np.clip(rng.gamma(2.2, 3.2, size=n).round().astype(int), 0, 35)
    age = np.clip(22 + exp + rng.integers(0, 9, size=n), 21, 64)
    edu = rng.choice(["High School", "Bachelor's", "Master's", "PhD"], size=n, p=[0.18, 0.47, 0.27, 0.08])
    edu_bonus = pd.Series(edu).map({"High School": 0.85, "Bachelor's": 1.0, "Master's": 1.15, "PhD": 1.3}).to_numpy()

    def level(p):  # turn a 0-1 propensity into Low/Medium/High
        u = np.clip(p + rng.normal(0, 0.18), 0, 1)
        return "Low" if u < 0.4 else ("Medium" if u < 0.7 else "High")

    # Adoption rises a little each year
    ai_adopt = np.array([level(profile[i][1] + 0.04 * (y - 2022)) for i, y in zip(industries, year)])
    risk = np.array([level(profile[i][2] - 0.012 * min(e, 15)) for i, e in zip(industries, exp)])

    base = np.array([profile[i][0] for i in industries])
    sal_before = (base * edu_bonus * (1 + 0.025 * exp) * rng.lognormal(0, 0.12, size=n)).round(-2)

    # Job status depends mainly on automation risk
    status = []
    for r in risk:
        p = {"Low": [0.70, 0.27, 0.03], "Medium": [0.40, 0.48, 0.12], "High": [0.18, 0.47, 0.35]}[r]
        status.append(rng.choice(STATUS_ORDER, p=p))
    status = np.array(status)

    adopt_num = pd.Series(ai_adopt).map({"Low": 0, "Medium": 1, "High": 2}).to_numpy()
    status_eff = pd.Series(status).map({"Unchanged": 0.01, "Modified": 0.06, "Replaced": -0.12}).to_numpy()
    sal_after = (sal_before * (1 + status_eff + 0.02 * adopt_num + 0.008 * (year - 2022) + rng.normal(0, 0.03, n))).round(-2)
    productivity = (4 + 7 * adopt_num + 1.2 * (year - 2022)
                    + pd.Series(status).map({"Unchanged": -2, "Modified": 5, "Replaced": -6}).to_numpy()
                    + rng.normal(0, 5, n)).round(2)

    df = pd.DataFrame({
        "Employee_ID": [f"EMP{i:04d}" for i in range(1, n + 1)],
        "Year": year,
        "Industry": industries,
        "Job_Role": job_role,
        "Age": age,
        "Years_Experience": exp,
        "Education_Level": edu,
        "AI_Adoption_Level": ai_adopt,
        "Automation_Risk": risk,
        "Salary_Before_AI": sal_before,
        "Salary_After_AI": sal_after,
        "Productivity_Change_Pct": productivity,
        "Job_Status": status,
    })
    df = df.astype({c: object for c in text_cols(df)})  # plain object dtype for text columns
    return inject_imperfections(df, seed=seed)


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Make column names code-friendly, e.g. 'Productivity_Change_%' → 'Productivity_Change_Pct'."""
    df = df.copy()
    df.columns = (pd.Index(df.columns).astype(str).str.strip()
                  .str.replace("%", "Pct", regex=False)
                  .str.replace(r"[^\w]+", "_", regex=True)
                  .str.replace(r"_+", "_", regex=True).str.strip("_"))
    df = df.rename(columns={"Productivity_Change": "Productivity_Change_Pct"})
    return df


@st.cache_data(max_entries=3, show_spinner=False)
def load_csv(data: bytes, dirty: bool) -> pd.DataFrame:
    """Parse CSV bytes (cached by content). Optionally add Unit 2 practice imperfections."""
    import io
    df = normalize_columns(pd.read_csv(io.BytesIO(data)))
    # Use plain object dtype for text columns so NaN injection / str methods behave identically everywhere
    for c in df.columns:
        if not pd.api.types.is_numeric_dtype(df[c]):
            df[c] = df[c].astype(object)
    return inject_imperfections(df, seed=11) if dirty else df



# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────
def num_cols(df):
    return [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]


def text_cols(df):
    return [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]


def has(df, *cols):
    return all(c in df.columns for c in cols)


def order_for(values, preferred):
    vals = [v for v in pd.Series(values).dropna().astype(str).unique()]
    return [p for p in preferred if p in vals] + sorted(v for v in vals if v not in preferred)


ORDINAL_COLS = {"Education_Level", "AI_Adoption_Level", "Automation_Risk", "Experience_Tier", "Job_Satisfaction"}
INTERVAL_COLS = {"Year"}  # calendar years have no true zero → interval scale


def classify_columns(df):
    """Unit 1: classify every column into Data Type and Measurement Scale."""
    rows = []
    for c in df.columns:
        s = df[c]
        if c in ORDINAL_COLS:
            dtype, scale = "Categorical", "Ordinal"
        elif c.endswith("_ID"):
            dtype, scale = "Categorical", "Nominal"
        elif pd.api.types.is_numeric_dtype(s):
            whole = s.dropna().pipe(lambda x: bool(len(x)) and np.allclose(x, np.round(x)))
            continuous = (not whole) or "Salary" in c or "Pct" in c
            dtype = "Numerical - Continuous" if continuous else "Numerical - Discrete"
            scale = "Interval" if c in INTERVAL_COLS else "Ratio"
        else:
            dtype, scale = "Categorical", "Nominal"
        rows.append({"Column": c, "Data Type": dtype, "Measurement Scale": scale,
                     "Unique Values": int(s.nunique()), "Missing": int(s.isna().sum())})
    return pd.DataFrame(rows)


def quick_stats(df):
    return {"rows": len(df), "cols": df.shape[1], "dups": int(df.duplicated().sum()),
            "missing": int(df.isna().sum().sum())}


def fmt(v):
    """Readable cell value for the change tables (also keeps Arrow happy with mixed types)."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "(missing)"
    if isinstance(v, str):
        return f'"{v}"' if v != v.strip() else v   # show stray spaces explicitly
    if isinstance(v, (float, np.floating)) and float(v).is_integer():
        return f"{v:,.0f}"
    if isinstance(v, (float, np.floating)):
        return f"{v:,.4f}".rstrip("0").rstrip(".")
    return str(v)


# ──────────────────────────────────────────────────────────────────────────────
# Change tracking for Unit 2
#   Rows keep their original index through every step, so each change can be traced
#   back to the exact original row.
# ──────────────────────────────────────────────────────────────────────────────
def apply_step(new_df, step_name, detail):
    """Replace the working dataset and record what this step changed."""
    before = st.session_state.df
    idx = before.index.intersection(new_df.index)
    common = [c for c in before.columns if c in new_df.columns]
    b, a = before.loc[idx, common], new_df.loc[idx, common]
    differs = ~((b == a) | (b.isna() & a.isna()))

    changes = []
    for row, col in differs.stack()[lambda s: s].index:
        changes.append({"Row #": int(row) + 1,
                        "Employee_ID": before.at[row, "Employee_ID"] if "Employee_ID" in before else "",
                        "Column": col, "Original value": fmt(b.at[row, col]),
                        "New value": fmt(a.at[row, col]), "Changed by": step_name})
    removed = before.index.difference(new_df.index)
    added = [c for c in new_df.columns if c not in before.columns]

    st.session_state.changes.extend(changes)
    st.session_state.removed.extend((int(i), step_name) for i in removed)
    st.session_state.added_cols.extend(added)

    s = quick_stats(new_df)
    st.session_state.history.append({
        "Step": len(st.session_state.history) + 1, "Transformation": step_name, "Details": detail,
        "Rows": s["rows"], "Columns": s["cols"], "Duplicates": s["dups"], "Missing": s["missing"],
        "Rows removed": len(removed), "Cells changed": len(changes), "Columns added": len(added),
    })
    st.session_state.df = new_df
    rerun()


def reset_state(raw):
    st.session_state.raw_df = raw.copy()
    st.session_state.df = raw.copy()
    st.session_state.log = []          # kept for compatibility (derived from history below)
    st.session_state.history = []
    st.session_state.changes = []
    st.session_state.removed = []
    st.session_state.added_cols = []


# ──────────────────────────────────────────────────────────────────────────────
# Page layout (no sidebar, no tabs):
#   top bar (brand · pill navigation · download) → dataset panel → Overview or one unit
# ──────────────────────────────────────────────────────────────────────────────
BUNDLED = Path(__file__).with_name("ai_job_impact.csv")

PAGES = ["Overview", "Unit 1  EDA", "Unit 2  Cleaning", "Unit 3  Statistics", "Unit 4  Visuals", "Unit 5  Pandas"]
UNITS = [
    ("1", "Explore the dataset", "What the data contains, how each column is measured, and how complete it is.",
     "linear-gradient(120deg,#2F6BFF,#8B5CF6)"),
    ("2", "Clean and transform", "Fix duplicates, labels and gaps, and watch every change land in the data.",
     "linear-gradient(120deg,#FF7A45,#FFB020)"),
    ("3", "Statistics and analysis", "Centre, spread, groups, relationships between variables, and trends over time.",
     "linear-gradient(120deg,#1FB57A,#2F6BFF)"),
    ("4", "Visualize the data", "Twenty-two charts on amounts, distributions, associations, uncertainty and proportions.",
     "linear-gradient(120deg,#8B5CF6,#F43F5E)"),
    ("5", "Work with pandas", "The pandas toolkit behind the dashboard: structures, files, databases, merging and reshaping.",
     "linear-gradient(120deg,#F43F5E,#FF7A45)"),
]

bar1, bar2, bar3 = st.columns([1.35, 5.2, 1.25], gap="small")
bar1.markdown('<div class="brand"><span class="mark"></span><div>AI Workforce Lab'
              "<small>DEV mini-project</small></div></div>", unsafe_allow_html=True)
with bar2:
    page = st.radio("Section", PAGES, horizontal=True, label_visibility="collapsed", key="page_choice")
download_slot = bar3.empty()
page_idx = PAGES.index(page)
unit_idx = page_idx - 1          # -1 = Overview, 0..4 = Units 1..5

panel = st.expander("Dataset settings: source, reset and practice data", expanded=False)
with panel:
    p1, p2, p3 = st.columns([2, 2, 1.3], gap="large")
    options = ["Built-in demo dataset (250 rows)"]
    if BUNDLED.exists():
        options.append(f"Bundled CSV ({BUNDLED.name})")
    options.append("Upload a CSV")
    source = p1.radio("Data source", options)
    uploaded, dirty = None, False
    with p2:
        if source == "Upload a CSV":
            uploaded = st.file_uploader("Upload a .csv file", type=["csv"])
        if source != options[0]:
            dirty = st.checkbox("Add practice imperfections", value=True,
                                help="Injects ~15 duplicates, ~20 missing values and ~15 messy labels "
                                     "so the Unit 2 steps have something to fix.")
        else:
            st.caption("250 employee records generated by the app, with duplicates, missing values and "
                       "inconsistent labels left in on purpose for Unit 2.")

if source.startswith("Built-in"):
    raw, key = generate_dataset(), "builtin"
elif source.startswith("Bundled"):
    raw, key = load_csv(BUNDLED.read_bytes(), dirty), f"bundled-{dirty}"
elif uploaded is not None:
    data = uploaded.getvalue()
    raw, key = load_csv(data, dirty), f"upload-{uploaded.name}-{len(data)}-{dirty}"
else:
    raw, key = generate_dataset(), "builtin"
    panel.caption("No file uploaded yet, so the built-in dataset is shown.")

if st.session_state.get("source_key") != key or "history" not in st.session_state:
    st.session_state.source_key = key
    reset_state(raw)

raw_df: pd.DataFrame = st.session_state.raw_df
df: pd.DataFrame = st.session_state.df
st.session_state.log = [h["Details"] for h in st.session_state.history]

with panel:
    with p3:
        if st.button("Reset to original dataset", **STRETCH):
            reset_state(st.session_state.raw_df)
            rerun()
        steps_done = st.session_state.history
        st.caption("Applied steps: " + (", ".join(h["Transformation"].lower() for h in steps_done)
                                        if steps_done else "none yet"))
with download_slot:
    st.download_button("Download CSV", data=df.to_csv(index=False).encode("utf-8"),
                       file_name="ai_job_market_processed.csv", mime="text/csv", **STRETCH)

cur, orig = quick_stats(df), quick_stats(raw_df)


def vs_raw(now, before):
    d = now - before
    return f"{d:+,} vs original" if d else None


# ── small HTML/SVG building blocks for the Overview ──────────────────────────
def spark_bars(values, color, n_hi=None, w=240, h=44):
    """Thin bar sparkline (SVG). The last n_hi bars are drawn in full colour, the rest softened."""
    v = np.asarray([0 if pd.isna(x) else x for x in values], dtype=float)
    if len(v) == 0 or v.max() <= 0:
        return ""
    n = len(v)
    gap = 2
    bw = max((w - gap * (n - 1)) / n, 1)
    n_hi = n if n_hi is None else n_hi
    out = []
    for i, x in enumerate(v):
        bh = max(2, x / v.max() * (h - 2))
        op = 1 if i >= n - n_hi else 0.28
        out.append(f'<rect x="{i * (bw + gap):.1f}" y="{h - bh:.1f}" width="{bw:.1f}" height="{bh:.1f}" '
                   f'rx="1.5" fill="{color}" opacity="{op}"/>')
    return f'<svg viewBox="0 0 {w} {h}" width="100%" height="{h}" preserveAspectRatio="none">{"".join(out)}</svg>'


def hist_counts(s, bins=28):
    s = pd.Series(s).dropna()
    if s.empty or s.nunique() < 2:
        return []
    return np.histogram(s, bins=bins)[0]


def gauge_svg(value):
    """Semicircle gauge in three colour zones with a marker at value (0-100)."""
    cx, cy, r = 110, 110, 86

    def pt(p):
        ang = np.pi * (1 - p / 100)
        return cx + r * np.cos(ang), cy - r * np.sin(ang)

    def arc(p0, p1, color):
        (x0, y0), (x1, y1) = pt(p0), pt(p1)
        return (f'<path d="M {x0:.1f} {y0:.1f} A {r} {r} 0 0 1 {x1:.1f} {y1:.1f}" stroke="{color}" '
                f'stroke-width="16" fill="none" stroke-linecap="round"/>')
    mx, my = pt(max(0, min(100, value)))
    return (f'<svg viewBox="0 0 220 128" width="100%" height="150">'
            + arc(1, 58, "#FF7A45") + arc(62, 84, "#1FB57A") + arc(88, 99, "#2F6BFF")
            + f'<circle cx="{mx:.1f}" cy="{my:.1f}" r="10" fill="#FFFFFF" stroke="#141A2E" stroke-width="3"/>'
            + f'<text x="110" y="100" text-anchor="middle" font-size="30" font-weight="800" fill="#141A2E" '
              f'font-family="Plus Jakarta Sans, Segoe UI, sans-serif">{value:.1f}%</text>'
            + '<text x="110" y="120" text-anchor="middle" font-size="11" fill="#5E6782" '
              'font-family="Plus Jakarta Sans, Segoe UI, sans-serif">data quality score</text></svg>')


def glass(html, cls=""):
    st.markdown(f'<div class="g-card {cls}">{html}</div>', unsafe_allow_html=True)


# ── Page title ───────────────────────────────────────────────────────────────
if unit_idx < 0:
    level_cols_o = [c for c in ["AI_Adoption_Level", "Automation_Risk", "Job_Status"] if c in df]
    messy_o = sum(int((~df[c].dropna().astype(str).isin(set(LEVEL_ORDER) | set(STATUS_ORDER))).sum())
                  for c in level_cols_o)
    n_ind = df["Industry"].nunique() if "Industry" in df else 0
    st.markdown(
        '<div class="hello"><div><h1>How AI is reshaping work</h1>'
        f'<p>{df["Employee_ID"].nunique() if "Employee_ID" in df else len(df):,} employees'
        + (f" across {n_ind} industries" if n_ind else "")
        + ". Start here, then work through Units 1 to 5.</p></div>"
        '<div class="chips">'
        f'<span class="chip"><span class="dot" style="background:#2F6BFF"></span>{cur["rows"]:,} rows</span>'
        f'<span class="chip"><span class="dot" style="background:#8B5CF6"></span>{cur["cols"]} columns</span>'
        f'<span class="chip"><span class="dot" style="background:#FF7A45"></span>{cur["dups"]} duplicates</span>'
        f'<span class="chip"><span class="dot" style="background:#F43F5E"></span>{cur["missing"]} missing</span>'
        "</div></div>", unsafe_allow_html=True)

    # Row 1: cleaning checklist | hero with pay meter | data quality gauge
    r1a, r1b, r1c = st.columns([1.05, 1.75, 1.1], gap="medium")
    with r1a:
        done = {h["Transformation"] for h in st.session_state.history}
        steps = [("Remove duplicate rows", "Remove duplicate rows"),
                 ("Standardize text labels", "Standardize text labels"),
                 ("Handle missing data", "Fill or drop missing values"),
                 ("Create experience tiers", "Bin experience into tiers")]
        n_done = sum(s in done for s, _ in steps)
        items = "".join(f'<div class="check {"done" if s in done else ""}"><span class="box"></span>'
                        f'<span class="t">{label}</span></div>' for s, label in steps)
        glass(f'<h4>Cleaning progress</h4><div class="sub">The four Unit 2 steps, in order.</div>'
             f'<div style="display:flex;justify-content:space-between;font-size:.78rem;font-weight:700">'
             f'<span>{n_done} of 4 done</span><span>{n_done * 25}%</span></div>'
             f'<div class="progress"><div style="width:{n_done * 25}%"></div></div>{items}')
    with r1b:
        meter = ""
        if has(df, "Salary_Before_AI", "Salary_After_AI"):
            sb, sa = df["Salary_Before_AI"].mean(), df["Salary_After_AI"].mean()
            top = max(sb, sa)
            change = (sa - sb) / sb * 100
            meter = (
                '<div class="meter2">'
                f'<div class="row"><span>Before AI</span><div class="track"><div class="fill" style="width:'
                f'{sb / top * 100:.1f}%;background:linear-gradient(90deg,#FFB020,#FF7A45)"></div></div>'
                f'<span class="amt">${sb:,.0f}</span></div>'
                f'<div class="row"><span>After AI</span><div class="track"><div class="fill" style="width:'
                f'{sa / top * 100:.1f}%;background:linear-gradient(90deg,#8B5CF6,#2F6BFF)"></div></div>'
                f'<span class="amt">${sa:,.0f}</span></div></div>'
                f'<p style="margin:10px 0 0;font-size:.82rem">Average pay '
                f'{"rose" if change >= 0 else "fell"} by <b>{abs(change):.2f}%</b> after AI adoption.</p>'
            )
        glass('<h2>Average pay moved after AI, but not for everyone</h2>'
             "<p>Orange marks pay before AI and blue marks pay after AI, in every chart of this dashboard. "
             "Some roles gained, others were modified or replaced.</p>" + meter, "hero2")
    with r1c:
        quality = 100 * (1 - (cur["missing"] + cur["dups"] * max(cur["cols"], 1) + messy_o)
                         / max(cur["rows"] * max(cur["cols"], 1), 1))
        tag = lambda n: (f'<span class="tag warn">{n} to fix</span>' if n else '<span class="tag ok">Clean</span>')
        glass('<h4>Data quality</h4>' + gauge_svg(quality)
             + f'<div class="issue"><span>Duplicate rows</span>{tag(cur["dups"])}</div>'
             + f'<div class="issue"><span>Missing values</span>{tag(cur["missing"])}</div>'
             + f'<div class="issue"><span>Inconsistent labels</span>{tag(messy_o)}</div>')

    # Row 2: four KPI cards with sparklines
    k = st.columns(4, gap="medium")
    kpis = []
    if "Years_Experience" in df:
        kpis.append(("Employees", f"{df['Employee_ID'].nunique() if 'Employee_ID' in df else len(df):,}",
                     f'<span class="tag blue">{n_ind} industries</span>', "By years of experience",
                     hist_counts(df["Years_Experience"]), "#2F6BFF"))
    if has(df, "Salary_Before_AI", "Salary_After_AI"):
        ch = (df["Salary_After_AI"].mean() - df["Salary_Before_AI"].mean()) / df["Salary_Before_AI"].mean() * 100
        kpis.append(("Avg salary after AI", f"${df['Salary_After_AI'].mean():,.0f}",
                     f'<span class="tag {"up" if ch >= 0 else "down"}">{ch:+.1f}%</span>', "Salary distribution",
                     hist_counts(df["Salary_After_AI"]), "#8B5CF6"))
    if "Productivity_Change_Pct" in df:
        pm = df["Productivity_Change_Pct"].mean()
        kpis.append(("Avg productivity change", f"{pm:+.1f}%",
                     f'<span class="tag {"up" if pm >= 0 else "down"}">{"gain" if pm >= 0 else "loss"}</span>',
                     "Productivity change distribution", hist_counts(df["Productivity_Change_Pct"]), "#1FB57A"))
    if "Job_Status" in df:
        rep = (df["Job_Status"].astype(str).str.strip().str.lower() == "replaced").mean() * 100
        by_ind = (df.assign(_r=df["Job_Status"].astype(str).str.strip().str.lower() == "replaced")
                  .groupby("Industry")["_r"].mean().sort_values() * 100) if "Industry" in df else pd.Series(dtype=float)
        kpis.append(("Jobs replaced", f"{rep:.1f}%", '<span class="tag down">at risk</span>',
                     "Replaced share by industry, lowest to highest", by_ind.values, "#F43F5E"))
    for col, (label, val, chip, cap, series, color) in zip(k, kpis):
        with col:
            glass(f'<div class="kpi"><div class="label"><span>{label}</span></div>'
                 f'<div class="val">{val} {chip}</div><div class="cap">{cap}</div>'
                 f'{spark_bars(series, color, n_hi=max(3, len(series) // 3))}</div>')

    # Row 3: job status segmented bar | pipeline log
    r3a, r3b = st.columns([1.35, 1], gap="medium")
    with r3a:
        if "Job_Status" in df:
            js = df["Job_Status"].astype(str).str.strip().str.title().value_counts(normalize=True)
            shares = [(s, js.get(s, 0.0)) for s in STATUS_ORDER]
            colors = {"Unchanged": "#1FB57A", "Modified": "#FFB020", "Replaced": "#F43F5E"}
            blocks, total_blocks = [], 48
            counts = [int(round(p * total_blocks)) for _, p in shares]
            counts[-1] = total_blocks - sum(counts[:-1])
            for (s, _), n in zip(shares, counts):
                blocks += [f'<i style="background:{colors[s]}"></i>'] * max(n, 0)
            top = "".join(f'<span style="flex:{max(p, .0001)};color:{colors[s]}">{p * 100:.0f}%</span>'
                          for s, p in shares)
            legend = "".join(f'<span><span class="dot" style="background:{colors[s]}"></span> {s}</span>'
                             for s, _ in shares)
            glass('<h4>What happened to jobs after AI</h4>'
                 '<div class="sub">Every block is about 2% of employees.</div>'
                 f'<div class="seg-top">{top}</div><div class="seg">{"".join(blocks)}</div>'
                 f'<div class="seg-legend">{legend}</div>')
    with r3b:
        hist = st.session_state.history
        if hist:
            rows_html = "".join(
                f'<tr><td>{h["Step"]}</td><td>{h["Transformation"]}</td><td>{h["Rows"]:,}</td>'
                f'<td>{h["Cells changed"] + h["Rows removed"]}</td><td><span class="tag ok">Done</span></td></tr>'
                for h in hist[-5:])
        else:
            rows_html = "".join(
                f'<tr><td>{i}</td><td>{s}</td><td>-</td><td>-</td><td><span class="tag grey">Pending</span></td></tr>'
                for i, (s, _) in enumerate(steps, 1))
        glass('<h4>Pipeline log</h4><div class="sub">Steps applied in Unit 2.</div>'
             '<table class="g-table"><tr><th>#</th><th>Step</th><th>Rows</th><th>Changes</th><th>Status</th></tr>'
             f"{rows_html}</table>")

    # Row 4: two colourful charts
    r4a, r4b = st.columns([1.6, 1], gap="medium")
    with r4a:
        if has(df, "Industry", "Salary_Before_AI", "Salary_After_AI"):
            sal = (df.groupby("Industry")[["Salary_Before_AI", "Salary_After_AI"]].mean().reset_index()
                   .melt(id_vars="Industry", var_name="Period", value_name="Average salary"))
            sal["Period"] = sal["Period"].map({"Salary_Before_AI": "Before AI", "Salary_After_AI": "After AI"})
            fig = px.bar(sal, x="Industry", y="Average salary", color="Period", barmode="group",
                         color_discrete_map={"Before AI": "#FF7A45", "After AI": "#2F6BFF"},
                         title="Average salary by industry, before and after AI")
            fig.update_traces(marker_line_width=0)
            fig.update_yaxes(tickprefix="$", tickformat=",.0f")
            fig.update_xaxes(title_text="")
            chart(fig, 360)
    with r4b:
        if "AI_Adoption_Level" in df:
            ad = df["AI_Adoption_Level"].astype(str).str.strip().str.title().replace({"Med": "Medium"})
            ad = ad.value_counts().reindex(LEVEL_ORDER).dropna().reset_index()
            ad.columns = ["AI adoption", "Employees"]
            fig = px.pie(ad, names="AI adoption", values="Employees", hole=0.62, color="AI adoption",
                         color_discrete_map=LEVEL_COLORS, title="AI adoption level")
            fig.update_traces(textinfo="percent", textfont=dict(color="white", size=13),
                              marker=dict(line=dict(color="white", width=3)))
            chart(fig, 360)
else:
    n_, title_, lede_, grad_ = UNITS[unit_idx]
    st.markdown(f'<div class="g-card unit-banner" style="--ug:{grad_}"><span class="num">{n_}</span>'
                f'<div><h2>{title_}</h2><p>{lede_}</p></div></div>', unsafe_allow_html=True)
    st.write("")

# ══════════════════════════════════════════════════════════════════════════════
# UNIT 1 — EDA & Data Types
# ══════════════════════════════════════════════════════════════════════════════
if unit_idx == 0:
    section("1.1  Key figures", "Headline numbers from the current dataset.")
    k1, k2, k3, k4 = st.columns(4)
    n_emp = df["Employee_ID"].nunique() if "Employee_ID" in df else len(df)
    k1.metric("Total employees", f"{n_emp:,}", help="Unique Employee_IDs")
    if has(df, "Salary_Before_AI", "Salary_After_AI"):
        sb, sa = df["Salary_Before_AI"].mean(), df["Salary_After_AI"].mean()
        k2.metric("Avg salary before AI", f"${sb:,.0f}")
        k3.metric("Avg salary after AI", f"${sa:,.0f}", delta=f"{(sa - sb) / sb * 100:+.2f}%")
    if "Automation_Risk" in df:
        high = (df["Automation_Risk"].astype(str).str.strip().str.lower() == "high").mean() * 100
        k4.metric("High automation risk", f"{high:.1f}%")

    st.divider()
    section("1.2  Data types and measurement scales",
            "Nominal: unordered labels | Ordinal: ordered categories | "
            "Interval: equal gaps, no true zero (Year) | Ratio: equal gaps with a true zero.")
    c1, c2 = st.columns([3, 2], gap="large")
    with c1:
        cls = classify_columns(df)
        st.dataframe(cls, hide_index=True, height=390, **STRETCH)
    with c2:
        counts = cls.groupby(["Data Type", "Measurement Scale"]).size().reset_index(name="Features")
        fig = px.bar(counts, y="Data Type", x="Features", color="Measurement Scale", orientation="h",
                     text="Features", title="Features by data type and scale",
                     color_discrete_sequence=[INDIGO, EMERALD, AMBER, "#0EA5E9"])
        fig.update_layout(barmode="stack")
        fig.update_yaxes(title_text="")
        chart(fig, 390)

    st.divider()
    section("1.3  Data quality", "Missing values per column. Updates when you handle missing data in Unit 2.")
    c1, c2 = st.columns([3, 2], gap="large")
    with c1:
        miss = df.isna().sum().reset_index()
        miss.columns = ["Column", "Missing values"]
        fig = px.bar(miss, x="Column", y="Missing values", text="Missing values",
                     title="Missing values per column", color_discrete_sequence=[INDIGO])
        fig.update_xaxes(tickangle=-35, title_text="")
        chart(fig, 360)
    with c2:
        complete = int(df.notna().all(axis=1).sum())
        quality = pd.DataFrame({
            "Check": ["Rows", "Columns", "Duplicate rows", "Missing cells", "Complete rows", "Completeness"],
            "Value": [f"{cur['rows']:,}", f"{cur['cols']}", f"{cur['dups']}", f"{cur['missing']}",
                      f"{complete:,}", f"{(1 - cur['missing'] / max(df.size, 1)) * 100:.2f}%"],
        })
        st.markdown("**Quality summary**")
        st.dataframe(quality, hide_index=True, **STRETCH)

    st.divider()
    section("1.4  Data preview", "Current dataset. Missing cells are highlighted in red.")
    preview = df if df.size <= 200_000 else df.head(1000)
    st.dataframe(preview.style.highlight_null(color=HL_MISSING).format(precision=2),
                 height=380, **STRETCH)

# ══════════════════════════════════════════════════════════════════════════════
# UNIT 2 — Transformation & Preprocessing
# ══════════════════════════════════════════════════════════════════════════════
if unit_idx == 1:
    hist = st.session_state.history
    done = {h["Transformation"] for h in hist}

    def status(name):
        cls_, txt = ("done", "Applied") if name in done else ("todo", "Not applied")
        return f'<span class="status {cls_}">{txt}</span>'

    section("2.1  Preprocessing steps",
            "Recommended order: 1 Deduplicate, 2 Standardize labels, 3 Handle missing data, 4 Binning. "
            "Every step updates the whole dashboard and the downloadable CSV.")

    level_cols = [c for c in ["AI_Adoption_Level", "Automation_Risk", "Job_Status"] if c in df]
    canon = set(LEVEL_ORDER) | set(STATUS_ORDER)
    messy = sum(int((~df[c].dropna().astype(str).isin(canon)).sum()) for c in level_cols)

    r1c1, r1c2 = st.columns(2, gap="medium")
    with r1c1, card():
        name = "Remove duplicate rows"
        st.markdown(f'<div class="card-title">Step 1. Data deduplication &nbsp;{status(name)}</div>'
                    f'<div class="card-desc">Drops exact repeated rows with df.drop_duplicates(). '
                    f'Found now: <b>{cur["dups"]}</b> duplicate rows.</div>', unsafe_allow_html=True)
        if st.button("Remove duplicate rows", type="primary", **STRETCH):
            new = df.drop_duplicates()
            apply_step(new, name, f"Removed {len(df) - len(new)} duplicate rows with df.drop_duplicates()")

    with r1c2, card():
        name = "Standardize text labels"
        st.markdown(f'<div class="card-title">Step 2. Replacing and standardizing values &nbsp;{status(name)}</div>'
                    f'<div class="card-desc">Trims spaces and fixes case/abbreviations such as "high", "Med", '
                    f'"low ". Found now: <b>{messy}</b> inconsistent labels.</div>', unsafe_allow_html=True)
        if st.button("Standardize text labels", type="primary", **STRETCH):
            new = df.copy()
            for c in text_cols(new):
                new[c] = new[c].map(lambda v: v.strip() if isinstance(v, str) else v)
            # .title() only on level/status columns: a blanket .title() would turn
            # "IT & Software" into "It & Software" and "Bachelor's" into "Bachelor'S".
            synonyms = {"med": "Medium", "mid": "Medium", "hi": "High", "lo": "Low"}
            for c in level_cols:
                new[c] = new[c].map(lambda v: synonyms.get(v.lower(), v.title()) if isinstance(v, str) else v)
            apply_step(new, name, "Trimmed spaces on text columns and standardized level/status labels")

    r2c1, r2c2 = st.columns(2, gap="medium")
    with r2c1, card():
        name = "Handle missing data"
        st.markdown(f'<div class="card-title">Step 3. Handling missing data &nbsp;{status(name)}</div>'
                    f'<div class="card-desc">Numbers use the mean or median; text columns use the most '
                    f'common value. Found now: <b>{cur["missing"]}</b> missing cells.</div>',
                    unsafe_allow_html=True)
        m1, m2 = st.columns([3, 2])
        method = m1.selectbox("Method", ["Mean Imputation", "Median Imputation", "Drop Rows with Nulls"],
                              label_visibility="collapsed")
        if m2.button("Apply fix", type="primary", **STRETCH):
            new = df.copy()
            n_missing = int(new.isna().sum().sum())
            if method == "Drop Rows with Nulls":
                new = new.dropna()
                detail = f"Dropped {len(df) - len(new)} rows containing missing values (df.dropna())"
            else:
                agg = "mean" if method.startswith("Mean") else "median"
                for c in new.columns[new.isna().any()]:
                    if pd.api.types.is_numeric_dtype(new[c]):
                        fill = getattr(new[c], agg)()
                        if np.allclose(new[c].dropna(), new[c].dropna().round()):
                            fill = round(fill)
                        new[c] = new[c].fillna(fill)
                    else:
                        new[c] = new[c].fillna(new[c].mode().iloc[0])
                detail = f"{method}: filled {n_missing} missing cells (text columns use the mode)"
            apply_step(new, name, detail)

    with r2c2, card():
        name = "Create experience tiers"
        st.markdown(f'<div class="card-title">Step 4. Discretization and binning &nbsp;{status(name)}</div>'
                    '<div class="card-desc">pd.cut() on Years_Experience creates a new column Experience_Tier: '
                    "Entry (0-3), Mid (4-8), Senior (9+).</div>", unsafe_allow_html=True)
        if st.button("Create experience tiers", type="primary", disabled="Years_Experience" not in df
                     or "Experience_Tier" in df, **STRETCH):
            new = df.copy()
            new["Experience_Tier"] = pd.cut(new["Years_Experience"], bins=[-np.inf, 3, 8, np.inf],
                                            labels=TIER_LABELS).astype(object)
            apply_step(new, name, "Binned Years_Experience into Experience_Tier with pd.cut() (3 bins)")

    # ── 2.2 Effect of each step ────────────────────────────────────────────────
    st.divider()
    section("2.2  Pipeline log", "Each applied step and its effect on the dataset, in order.")
    log_rows = [{"Step": 0, "Transformation": "Original dataset", "Details": "As loaded",
                 "Rows": orig["rows"], "Columns": orig["cols"], "Duplicates": orig["dups"],
                 "Missing": orig["missing"], "Rows removed": 0, "Cells changed": 0, "Columns added": 0}]
    log_df = pd.DataFrame(log_rows + hist)
    log_df = log_df[["Step", "Transformation", "Rows", "Columns", "Duplicates", "Missing",
                     "Rows removed", "Cells changed", "Columns added", "Details"]]
    try:
        cfg = {"Transformation": st.column_config.TextColumn(width="medium"),
               "Details": st.column_config.TextColumn(width="large")}
        st.dataframe(log_df, hide_index=True, column_config=cfg, **STRETCH)
    except Exception:
        st.dataframe(log_df, hide_index=True, **STRETCH)

    c1, c2 = st.columns(2, gap="large")
    with c1:
        comp = pd.DataFrame({
            "Metric": ["Total rows", "Duplicate rows", "Missing cells"] * 2,
            "Dataset": ["Original"] * 3 + ["Current"] * 3,
            "Count": [orig["rows"], orig["dups"], orig["missing"], cur["rows"], cur["dups"], cur["missing"]],
        })
        fig = px.bar(comp, x="Metric", y="Count", color="Dataset", barmode="group", text="Count",
                     title="Original vs current dataset",
                     color_discrete_map={"Original": "#B8C1CC", "Current": INDIGO})
        fig.update_xaxes(title_text="")
        chart(fig, 360)
    with c2:
        if "Experience_Tier" in df:
            tier = df["Experience_Tier"].value_counts().reindex(TIER_LABELS, fill_value=0).reset_index()
            tier.columns = ["Experience_Tier", "Employees"]
            fig = px.bar(tier, x="Experience_Tier", y="Employees", text="Employees", color="Experience_Tier",
                         title="Employees per experience tier",
                         color_discrete_sequence=[EMERALD, AMBER, INDIGO])
            fig.update_layout(showlegend=False)
            fig.update_xaxes(title_text="")
            chart(fig, 360)
        else:
            with card():
                st.markdown("**Employees per experience tier**")
                st.caption("Apply Step 4 (binning) to see how employees are distributed across the tiers.")

    # ── 2.3 What changed in the data ───────────────────────────────────────────
    st.divider()
    section("2.3  Changes in the dataset",
            "Compare the current dataset with the original: every edited value, removed row and new column.")
    changes = pd.DataFrame(st.session_state.changes,
                           columns=["Row #", "Employee_ID", "Column", "Original value", "New value", "Changed by"])
    removed = pd.DataFrame(st.session_state.removed, columns=["idx", "Removed by"])
    added_cols = [c for c in st.session_state.added_cols if c in df.columns]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Steps applied", len(hist))
    m2.metric("Rows removed", len(removed))
    m3.metric("Values changed", len(changes))
    m4.metric("Columns added", len(added_cols))

    view = st.radio("View", ["Updated dataset (highlighted)", "Changed values", "Removed rows", "Before vs after"],
                    horizontal=True, label_visibility="collapsed")

    if view == "Updated dataset (highlighted)":
        st.markdown(f'<div class="legend"><span style="background:{HL_CHANGED}">Changed value</span>'
                    f'<span style="background:{HL_ADDED}">New column</span>'
                    f'<span style="background:{HL_MISSING}">Still missing</span></div>', unsafe_allow_html=True)
        # Work in display row numbers (original index + 1) so they match "Row #" in the other views
        changed_cells = set(zip(changes["Row #"], changes["Column"]))
        shown = df.copy()
        shown.index = shown.index + 1
        changed_rows = sorted({r for r, _ in changed_cells if r in shown.index})
        only = st.checkbox(f"Show only rows with changes ({len(changed_rows)} rows)", value=bool(changed_rows))
        if only and changed_rows:
            shown = shown.loc[changed_rows]
        if shown.size > 200_000:
            shown = shown.head(1000)
        shown.index.name = "Row #"

        def highlight(frame):
            css = pd.DataFrame("", index=frame.index, columns=frame.columns)
            for c in added_cols:
                css[c] = f"background-color: {HL_ADDED}"
            for r, c in changed_cells:
                if r in css.index and c in css.columns:
                    css.at[r, c] = f"background-color: {HL_CHANGED}"
            return css.mask(frame.isna(), f"background-color: {HL_MISSING}")

        st.dataframe(shown.style.apply(highlight, axis=None).format(precision=2), height=420, **STRETCH)
        st.caption("Row numbers refer to the original dataset, so you can match them with the other views.")

    elif view == "Changed values":
        if changes.empty:
            st.info("No values have been changed yet. Apply Step 2 or Step 3 to see edited values here.")
        else:
            f1, f2 = st.columns(2)
            by_step = f1.multiselect("Filter by step", sorted(changes["Changed by"].unique()))
            by_col = f2.multiselect("Filter by column", sorted(changes["Column"].unique()))
            t = changes
            if by_step: t = t[t["Changed by"].isin(by_step)]
            if by_col: t = t[t["Column"].isin(by_col)]
            st.dataframe(t, hide_index=True, height=380, **STRETCH)
            summary = changes.groupby(["Changed by", "Column"]).size().reset_index(name="Values changed")
            fig = px.bar(summary, x="Column", y="Values changed", color="Changed by", text="Values changed",
                         title="Changed values per column", color_discrete_sequence=[AMBER, INDIGO, EMERALD])
            fig.update_xaxes(title_text="")
            chart(fig, 320)

    elif view == "Removed rows":
        if removed.empty:
            st.info("No rows have been removed yet. Apply Step 1 (or 'Drop Rows with Nulls' in Step 3).")
        else:
            rows = raw_df.loc[removed["idx"]].copy()
            rows.insert(0, "Removed by", removed["Removed by"].to_numpy())
            rows.index = rows.index + 1
            rows.index.name = "Row #"
            st.dataframe(rows.style.highlight_null(color=HL_MISSING).format(precision=2),
                         height=380, **STRETCH)
            st.caption("These are the original rows that are no longer in the dataset.")

    else:  # Before vs after
        cols_to_compare = [c for c in ["Education_Level", "AI_Adoption_Level", "Automation_Risk", "Job_Status"]
                           if c in raw_df]
        col = st.selectbox("Column", cols_to_compare + [c for c in added_cols])
        b1, b2 = st.columns(2, gap="large")
        with b1:
            st.markdown("**Original**")
            if col in raw_df:
                vc = raw_df[col].map(lambda v: fmt(v)).value_counts().rename_axis(col).reset_index(name="Count")
                st.dataframe(vc, hide_index=True, **STRETCH)
            else:
                st.caption("This column did not exist in the original dataset.")
        with b2:
            st.markdown("**Current**")
            vc = df[col].map(lambda v: fmt(v)).value_counts().rename_axis(col).reset_index(name="Count")
            st.dataframe(vc, hide_index=True, **STRETCH)
        st.caption('Values in quotes contain stray spaces, e.g. "HIGH ". "(missing)" marks empty cells.')

# ══════════════════════════════════════════════════════════════════════════════
# UNIT 3 — Descriptive statistics, grouping & time series
# ══════════════════════════════════════════════════════════════════════════════
if unit_idx == 2:
    numeric = [c for c in num_cols(df) if c != "Year"]

    section("3.1  Descriptive statistics", "Computed over all numeric columns (missing values are ignored).")
    mode = st.radio("Measure", ["Central tendency", "Measures of dispersion"], horizontal=True,
                    label_visibility="collapsed")
    if numeric:
        nd = df[numeric]
        if mode == "Central tendency":
            table = pd.DataFrame({"Mean": nd.mean(), "Median": nd.median(), "Mode": nd.mode().iloc[0]})
        else:
            table = pd.DataFrame({"Std Dev": nd.std(), "Variance": nd.var(),
                                  "IQR": nd.quantile(0.75) - nd.quantile(0.25), "Min": nd.min(), "Max": nd.max()})
        st.dataframe(table.style.format("{:,.2f}"), **STRETCH)

    st.divider()
    section("3.2  Grouping and aggregation", "df.groupby() on a chosen column, with the salary comparison chart.")
    group_opts = [c for c in ["Industry", "AI_Adoption_Level", "Automation_Risk", "Experience_Tier"] if c in df]
    by = st.selectbox("Group by", group_opts)
    c1, c2 = st.columns([1, 1], gap="large")
    with c1:
        aggs = {"Count": (by, "size")}
        if "Salary_Before_AI" in df: aggs["Mean salary before"] = ("Salary_Before_AI", "mean")
        if "Salary_After_AI" in df: aggs["Mean salary after"] = ("Salary_After_AI", "mean")
        if "Productivity_Change_Pct" in df: aggs["Mean productivity change %"] = ("Productivity_Change_Pct", "mean")
        grouped = df.groupby(by, dropna=False).agg(**aggs).reset_index()
        st.dataframe(grouped.style.format({k: "{:,.2f}" for k in aggs if k != "Count"}),
                     hide_index=True, height=360, **STRETCH)
    with c2:
        if has(df, "Salary_Before_AI", "Salary_After_AI"):
            sal = (df.groupby(by)[["Salary_Before_AI", "Salary_After_AI"]].mean().reset_index()
                   .melt(id_vars=by, var_name="Period", value_name="Average salary"))
            sal["Period"] = sal["Period"].map({"Salary_Before_AI": "Before AI", "Salary_After_AI": "After AI"})
            fig = px.bar(sal, x=by, y="Average salary", color="Period", barmode="group",
                         title=f"Average salary before vs after AI by {by}",
                         color_discrete_map={"Before AI": CORAL, "After AI": INDIGO})
            fig.update_yaxes(tickprefix="$", tickformat=",.0f")
            fig.update_xaxes(title_text="")
            chart(fig, 360)

    st.divider()
    section("3.3  Cross-tabulation and correlation",
            "pd.crosstab() of Industry by Job_Status, and the Pearson correlation of numeric features.")
    c1, c2 = st.columns([1, 1], gap="large")
    with c1:
        if has(df, "Industry", "Job_Status"):
            st.markdown("**Industry x Job_Status**")
            ct = pd.crosstab(df["Industry"], df["Job_Status"], margins=True, margins_name="Total")
            st.dataframe(ct, height=360, **STRETCH)
    with c2:
        if len(numeric) >= 2:
            corr = df[num_cols(df)].corr(method="pearson").round(2)
            fig = px.imshow(corr, text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                            title="Pearson correlation matrix", aspect="auto")
            chart(fig, 400)
            st.caption("Correlation measures linear association and does not imply causation.")

    st.divider()
    section("3.4  Time series", "Yearly averages: grouping by Year is equivalent to resampling to yearly frequency.")
    if has(df, "Year"):
        ts = (df.groupby("Year")[[c for c in ["Salary_After_AI", "Productivity_Change_Pct"] if c in df]]
              .mean().reset_index().melt(id_vars="Year", var_name="Metric", value_name="Average"))
        fig = px.line(ts, x="Year", y="Average", color="Metric", facet_col="Metric", markers=True,
                      title="Yearly trend 2022-2026: average salary after AI and average productivity change %",
                      color_discrete_map={"Salary_After_AI": INDIGO, "Productivity_Change_Pct": EMERALD})
        fig.update_yaxes(matches=None, showticklabels=True, title_text="")
        fig.update_xaxes(dtick=1)
        fig.update_layout(showlegend=False)
        fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
        chart(fig, 380)
    else:
        st.info("This dataset has no Year column, so a time series can't be drawn. "
                "Switch to the built-in dataset in the sidebar to see the 2022-2026 trend.")

    # ── 3.5-3.7 Types of analysis: univariate, bivariate, multivariate ──────────
    a3 = df.copy()
    if has(a3, "Salary_Before_AI", "Salary_After_AI"):
        a3["Salary_Change_Pct"] = (a3["Salary_After_AI"] - a3["Salary_Before_AI"]) / a3["Salary_Before_AI"] * 100
    num3 = [c for c in num_cols(a3) if not c.endswith("_ID")]
    cat3 = [c for c in text_cols(a3) if not c.endswith("_ID") and a3[c].nunique() <= 30]
    pref_orders = {"AI_Adoption_Level": LEVEL_ORDER, "Automation_Risk": LEVEL_ORDER,
                   "Job_Status": STATUS_ORDER, "Experience_Tier": TIER_LABELS}

    def order3(col):
        return order_for(a3[col], pref_orders.get(col, []))

    messy3 = sum(int((~a3[c].dropna().astype(str).isin(set(LEVEL_ORDER) | set(STATUS_ORDER))).sum())
                 for c in ["AI_Adoption_Level", "Automation_Risk", "Job_Status"] if c in a3)
    st.divider()
    if messy3:
        st.warning(f"{messy3} labels are not standardized yet (e.g. 'high', 'Med'), so some groups below appear "
                   "twice. Run Unit 2, Step 2 (Standardize text labels) for clean groups.")
    section("3.5  Univariate analysis",
            "One variable at a time: its centre, spread and shape (numeric), or its frequencies (categorical).")
    uv = st.selectbox("Variable", num3 + cat3, key="uni_var")
    c1, c2 = st.columns([2, 3], gap="large")
    if uv in num3:
        s = a3[uv].dropna()
        q1, q3 = s.quantile([0.25, 0.75])
        summary = pd.DataFrame({"Statistic": ["Count", "Mean", "Median", "Mode", "Std dev", "Min", "Q1 (25%)",
                                              "Q3 (75%)", "Max", "IQR", "Skewness", "Kurtosis"],
                                "Value": [len(s), s.mean(), s.median(), s.mode().iloc[0], s.std(), s.min(), q1, q3,
                                          s.max(), q3 - q1, stats.skew(s), stats.kurtosis(s)]})
        with c1:
            st.dataframe(summary.style.format({"Value": "{:,.2f}"}), hide_index=True, height=460, **STRETCH)
        with c2:
            fig = px.histogram(s.to_frame(), x=uv, nbins=30, marginal="box", color_discrete_sequence=[INDIGO],
                               title=f"Distribution of {uv}")
            fig.update_traces(marker_line_color="white", marker_line_width=1, selector=dict(type="histogram"))
            fig.add_vline(x=s.mean(), line_color=ROSE, line_width=2, line_dash="dash")
            fig.add_vline(x=s.median(), line_color=EMERALD, line_width=2)
            shape = ("roughly symmetric" if abs(stats.skew(s)) < 0.5
                     else "right-skewed (long tail of high values)" if stats.skew(s) > 0
                     else "left-skewed (long tail of low values)")
            chart(fig, 460, f"Dashed red line = mean, green line = median. The distribution is {shape}.")
    else:
        vc = a3[uv].value_counts(dropna=False)
        freq = pd.DataFrame({uv: [fmt(i) for i in vc.index], "Count": vc.values,
                             "Percent": (vc.values / vc.sum() * 100).round(2)})
        with c1:
            st.dataframe(freq, hide_index=True, height=420, **STRETCH)
            st.caption(f"{a3[uv].nunique()} categories. Most common: {freq.iloc[0, 0]} "
                       f"({freq.iloc[0, 2]:.1f}%).")
        with c2:
            order_u = [o for o in order3(uv)]
            fig = px.bar(freq, x=uv, y="Count", text="Count", color_discrete_sequence=[INDIGO],
                         category_orders={uv: order_u}, title=f"Frequency of each {uv} category")
            fig.update_xaxes(title_text="")
            chart(fig, 420)

    st.divider()
    section("3.6  Bivariate analysis",
            "Two variables together. The chart and test adapt to the variable types: numeric vs numeric, "
            "category vs numeric, or category vs category.")
    b1, b2 = st.columns(2)
    bx = b1.selectbox("Variable 1 (x)", num3 + cat3,
                      index=(num3 + cat3).index("Years_Experience") if "Years_Experience" in num3 else 0, key="bi_x")
    y_opts = [c for c in num3 + cat3 if c != bx]
    by_default = "Salary_After_AI" if "Salary_After_AI" in y_opts else y_opts[0]
    byv = b2.selectbox("Variable 2 (y)", y_opts, index=y_opts.index(by_default), key="bi_y")
    pair = a3[[bx, byv]].dropna()
    c1, c2 = st.columns([3, 2], gap="large")

    if bx in num3 and byv in num3:            # numeric vs numeric → scatter + correlation
        x, y = pair[bx].to_numpy(float), pair[byv].to_numpy(float)
        res = stats.linregress(x, y)
        rho, rho_p = stats.spearmanr(x, y)
        with c1:
            fig = px.scatter(pair, x=bx, y=byv, opacity=0.6, color_discrete_sequence=[INDIGO],
                             title=f"{byv} vs {bx} (scatter plot with linear fit)")
            xs = np.linspace(x.min(), x.max(), 100)
            fig.add_trace(go.Scatter(x=xs, y=res.intercept + res.slope * xs, mode="lines", name="Linear fit",
                                     line=dict(color=ROSE, width=2.5)))
            chart(fig, 420)
        with c2:
            strength = ("very weak" if abs(res.rvalue) < 0.2 else "weak" if abs(res.rvalue) < 0.4
                        else "moderate" if abs(res.rvalue) < 0.6 else "strong")
            st.markdown("**Numeric vs numeric**")
            st.dataframe(pd.DataFrame({
                "Measure": ["Pearson r", "Spearman rho", "R²", "Slope", "p-value (Pearson)", "Pairs used"],
                "Value": [f"{res.rvalue:.3f}", f"{rho:.3f}", f"{res.rvalue ** 2:.3f}", f"{res.slope:,.3f}",
                          f"{res.pvalue:.3g}", f"{len(pair):,}"]}), hide_index=True, **STRETCH)
            st.caption(f"A {strength} {'positive' if res.rvalue > 0 else 'negative'} linear relationship. "
                       "Correlation does not imply causation.")
    elif (bx in cat3) != (byv in cat3):       # category vs numeric → box plot + ANOVA
        cat, num = (bx, byv) if bx in cat3 else (byv, bx)
        groups = [g[num].to_numpy(float) for _, g in pair.groupby(cat) if len(g) > 1]
        f_stat, f_p = stats.f_oneway(*groups) if len(groups) > 1 else (np.nan, np.nan)
        with c1:
            fig = px.box(pair, x=cat, y=num, color=cat, category_orders={cat: order3(cat)},
                         color_discrete_sequence=PALETTE, title=f"{num} by {cat} (box plot)")
            fig.update_layout(showlegend=False)
            fig.update_xaxes(title_text="")
            chart(fig, 420)
        with c2:
            st.markdown("**Category vs numeric**")
            gm = (pair.groupby(cat)[num].agg(["count", "mean", "median", "std"])
                  .reindex([o for o in order3(cat) if o in pair[cat].astype(str).unique()]).round(2))
            st.dataframe(gm, **STRETCH)
            st.caption(f"One-way ANOVA: F = {f_stat:.2f}, p = {f_p:.3g}. "
                       + ("The group means differ significantly (p < 0.05)." if f_p < 0.05
                          else "No significant difference between group means (p ≥ 0.05)."))
    else:                                      # category vs category → crosstab heatmap + chi-square
        ct = pd.crosstab(pair[bx], pair[byv])
        ct = ct.reindex(index=[o for o in order3(bx) if o in ct.index],
                        columns=[o for o in order3(byv) if o in ct.columns])
        chi2, chi_p, dof, _ = stats.chi2_contingency(ct)
        cramers_v = np.sqrt(chi2 / (ct.to_numpy().sum() * (min(ct.shape) - 1))) if min(ct.shape) > 1 else np.nan
        with c1:
            pct = (ct.div(ct.sum(axis=1), axis=0) * 100).round(1)
            fig = px.imshow(pct, text_auto=True, aspect="auto", color_continuous_scale=["#EEF2FF", INDIGO],
                            title=f"{byv} share (%) within each {bx}")
            fig.update_layout(coloraxis_showscale=False)
            chart(fig, 420)
        with c2:
            st.markdown("**Category vs category**")
            st.dataframe(ct, **STRETCH)
            st.caption(f"Chi-square = {chi2:.2f}, dof = {dof}, p = {chi_p:.3g}, Cramér's V = {cramers_v:.2f}. "
                       + ("The two variables are associated (p < 0.05)." if chi_p < 0.05
                          else "No significant association (p ≥ 0.05)."))

    st.divider()
    section("3.7  Multivariate analysis", "Three or more variables at once.")
    c1, c2 = st.columns(2, gap="large")
    with c1:
        if has(a3, "Years_Experience", "Salary_After_AI", "Industry"):
            color_m = "AI_Adoption_Level" if "AI_Adoption_Level" in a3 else None
            fig = px.scatter(a3.dropna(subset=["Salary_After_AI"]), x="Years_Experience", y="Salary_After_AI",
                             facet_col="Industry", facet_col_wrap=3, color=color_m,
                             color_discrete_map=LEVEL_COLORS,
                             category_orders={color_m: order3(color_m)} if color_m else None,
                             opacity=0.65, title="Experience vs salary, split by industry and AI adoption")
            fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1], font=dict(color="#0F172A")))
            fig.update_traces(marker=dict(size=5))
            fig.update_yaxes(tickprefix="$", tickformat="~s", title_text="")
            fig.update_xaxes(title_text="")
            chart(fig, 460, "Four variables in one view (small multiples): experience (x), salary (y), "
                            "industry (panel) and AI adoption (colour).")
    with c2:
        dims_p = [c for c in ["Age", "Years_Experience", "Salary_Before_AI", "Salary_After_AI",
                              "Productivity_Change_Pct"] if c in a3]
        if len(dims_p) >= 3 and "AI_Adoption_Level" in a3:
            pc = a3.dropna(subset=dims_p + ["AI_Adoption_Level"]).copy()
            pc = pc[pc["AI_Adoption_Level"].isin(LEVEL_ORDER)]
            if len(pc) > 1500:
                pc = pc.sample(1500, random_state=1)
            pc["AI level (0=Low, 2=High)"] = pc["AI_Adoption_Level"].map({"Low": 0, "Medium": 1, "High": 2})
            fig = px.parallel_coordinates(pc, dimensions=dims_p, color="AI level (0=Low, 2=High)",
                                          color_continuous_scale=[EMERALD, AMBER, INDIGO],
                                          labels={"Age": "Age", "Years_Experience": "Experience",
                                                  "Salary_Before_AI": "Salary before", "Salary_After_AI": "Salary after",
                                                  "Productivity_Change_Pct": "Productivity %"},
                                          title="Parallel coordinates: each line is one employee")
            fig.update_layout(margin=dict(l=60, r=40, t=90, b=20))
            try:
                st.plotly_chart(fig.update_layout(height=460, paper_bgcolor="white",
                                                  font=dict(color="#0F172A", size=11),
                                                  title=dict(font=dict(size=14, color="#0F172A"))),
                                theme=None, **STRETCH)
            except TypeError:
                st.plotly_chart(fig, **STRETCH)
            st.markdown('<div class="note">Follow a line across the axes to see one employee\'s values; '
                        "colour shows AI adoption. Drag on an axis to filter.</div>", unsafe_allow_html=True)

    # Multiple linear regression: several predictors explaining one outcome
    preds = [c for c in ["Salary_Before_AI", "Years_Experience", "Productivity_Change_Pct", "Age"] if c in a3]
    if "Salary_After_AI" in a3 and len(preds) >= 2:
        st.markdown("**Multiple linear regression: what explains Salary_After_AI?**")
        chosen = st.multiselect("Predictors", preds, default=preds[:3], key="mlr")
        if chosen:
            m = a3.dropna(subset=chosen + ["Salary_After_AI"])
            X = np.column_stack([np.ones(len(m))] + [m[c].to_numpy(float) for c in chosen])
            yv = m["Salary_After_AI"].to_numpy(float)
            beta, *_ = np.linalg.lstsq(X, yv, rcond=None)
            fitted = X @ beta
            r2 = 1 - np.sum((yv - fitted) ** 2) / np.sum((yv - yv.mean()) ** 2)
            # standardized coefficients make predictors with different units comparable
            std_beta = [beta[i + 1] * m[c].std() / yv.std() for i, c in enumerate(chosen)]
            c1, c2 = st.columns([2, 3], gap="large")
            with c1:
                st.dataframe(pd.DataFrame({"Predictor": ["Intercept"] + chosen,
                                           "Coefficient": beta.round(3),
                                           "Standardized": ["-"] + [f"{b:.3f}" for b in std_beta]}),
                             hide_index=True, **STRETCH)
                st.caption(f"R² = {r2:.3f}: the predictors together explain {r2:.1%} of the variation in "
                           "salary after AI. Standardized coefficients show which predictor matters most.")
            with c2:
                fig = px.scatter(x=fitted, y=yv, opacity=0.55, color_discrete_sequence=[INDIGO],
                                 labels={"x": "Predicted salary after AI", "y": "Actual salary after AI"},
                                 title="Predicted vs actual salary after AI")
                lo_, hi_ = min(fitted.min(), yv.min()), max(fitted.max(), yv.max())
                fig.add_trace(go.Scatter(x=[lo_, hi_], y=[lo_, hi_], mode="lines", name="Perfect prediction",
                                         line=dict(color=ROSE, dash="dash", width=2)))
                fig.update_xaxes(tickprefix="$", tickformat=",.0f")
                fig.update_yaxes(tickprefix="$", tickformat=",.0f")
                chart(fig, 360)


# ══════════════════════════════════════════════════════════════════════════════
# UNIT 4 — Visualizing Data & Visualizing Distributions
#   (aesthetics, scales, coordinate systems, amounts, histograms/density, ECDF, Q-Q,
#    multiple & many distributions, associations, uncertainty, proportions)
# ══════════════════════════════════════════════════════════════════════════════
def kde_curve(values, bw=None, points=200):
    """Gaussian KDE with scipy (no seaborn/statsmodels needed). bw = bandwidth multiplier."""
    v = pd.Series(values).dropna().to_numpy(float)
    if len(v) < 3 or np.ptp(v) == 0:
        return np.array([]), np.array([])
    kde = stats.gaussian_kde(v)
    if bw:
        kde.set_bandwidth(kde.factor * bw)
    xs = np.linspace(v.min() - 0.1 * np.ptp(v), v.max() + 0.1 * np.ptp(v), points)
    return xs, kde(xs)


if unit_idx == 3:
    v = df.copy()
    if has(v, "Salary_Before_AI", "Salary_After_AI"):
        v["Salary_Change_Pct"] = (v["Salary_After_AI"] - v["Salary_Before_AI"]) / v["Salary_Before_AI"] * 100
    nums4 = [c for c in ["Salary_Change_Pct", "Productivity_Change_Pct", "Salary_After_AI", "Salary_Before_AI",
                         "Age", "Years_Experience"] if c in v]
    cats4 = [c for c in ["Industry", "AI_Adoption_Level", "Automation_Risk", "Job_Status", "Education_Level",
                         "Experience_Tier", "Gender", "Remote_Work"] if c in v]

    def cat_order(col):
        pref = {"AI_Adoption_Level": LEVEL_ORDER, "Automation_Risk": LEVEL_ORDER, "Job_Status": STATUS_ORDER,
                "Experience_Tier": TIER_LABELS}.get(col, [])
        return order_for(v[col], pref)

    messy4 = sum(int((~v[c].dropna().astype(str).isin(set(LEVEL_ORDER) | set(STATUS_ORDER))).sum())
                 for c in ["AI_Adoption_Level", "Automation_Risk", "Job_Status"] if c in v)
    if messy4:
        st.warning(f"{messy4} labels are not standardized yet (e.g. 'high', 'Med'), so some charts show them as "
                   "separate groups. Run Unit 2, Step 2 (Standardize text labels) for clean groups.")
    st.markdown('<div class="section-sub">Salary_Change_Pct = (Salary_After_AI - Salary_Before_AI) / '
                "Salary_Before_AI x 100 is derived for these charts. Each chart answers a different question "
                "about the dataset.</div>", unsafe_allow_html=True)

    # ── 4.1 Mapping data onto aesthetics, scales and coordinate systems ─────────
    section("4.1  Mapping data onto aesthetics, scales and coordinate systems")
    c1, c2 = st.columns(2, gap="large")
    with c1:
        if has(v, "Salary_Before_AI", "Salary_After_AI", "Industry"):
            size_col = "Years_Experience" if "Years_Experience" in v else None
            fig = px.scatter(v.dropna(subset=["Salary_After_AI"]), x="Salary_Before_AI", y="Salary_After_AI",
                             color="Industry", size=size_col, size_max=16, opacity=0.65,
                             color_discrete_sequence=PALETTE,
                             title="1. Salary before vs after AI (position, colour and size aesthetics)")
            lo, hi = v["Salary_Before_AI"].min(), v["Salary_Before_AI"].max()
            fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", name="No change (y = x)",
                                     line=dict(color="#0F172A", dash="dash", width=1.5)))
            fig.update_xaxes(tickprefix="$", tickformat=",.0f")
            fig.update_yaxes(tickprefix="$", tickformat=",.0f")
            chart(fig, 430, "x/y position = salaries, colour = industry, point size = years of experience. "
                            "Points above the dashed line got a raise after AI.")
    with c2:
        if has(v, "Industry", "Productivity_Change_Pct"):
            scale = st.radio("Coordinate system", ["Cartesian (bar)", "Polar (radial bar)"], horizontal=True,
                             key="coord")
            g = v.groupby("Industry")["Productivity_Change_Pct"].mean().sort_values().reset_index()
            if scale.startswith("Cartesian"):
                fig = px.bar(g, x="Productivity_Change_Pct", y="Industry", orientation="h",
                             text=g["Productivity_Change_Pct"].round(1), color_discrete_sequence=[INDIGO],
                             title="2. Average productivity change % by industry")
                fig.update_yaxes(title_text="")
            else:
                fig = px.bar_polar(g, r="Productivity_Change_Pct", theta="Industry", color="Industry",
                                   color_discrete_sequence=PALETTE,
                                   title="2. Average productivity change % by industry (polar coordinates)")
                fig.update_layout(showlegend=False,
                                  polar=dict(radialaxis=dict(showline=True, linecolor="#1E293B",
                                                             tickfont=dict(color="#0F172A")),
                                             angularaxis=dict(linecolor="#1E293B", tickfont=dict(color="#0F172A"))))
            chart(fig, 390, "The same numbers drawn in two coordinate systems: bars on x/y axes are easier "
                            "to compare precisely than radial bars.")

    st.divider()
    # ── 4.2 Visualizing amounts ────────────────────────────────────────────────
    section("4.2  Visualizing amounts")
    c1, c2 = st.columns(2, gap="large")
    with c1:
        if has(v, "Job_Role", "Salary_Change_Pct"):
            g = v.groupby("Job_Role")["Salary_Change_Pct"].mean().sort_values()
            g = pd.concat([g.head(6), g.tail(6)]).drop_duplicates().reset_index()
            g["Direction"] = np.where(g["Salary_Change_Pct"] >= 0, "Increase", "Decrease")
            fig = px.bar(g, x="Salary_Change_Pct", y="Job_Role", orientation="h", color="Direction",
                         color_discrete_map={"Increase": EMERALD, "Decrease": ROSE},
                         text=g["Salary_Change_Pct"].round(1),
                         title="3. Average salary change % by job role (lowest 6 and highest 6)")
            fig.update_yaxes(title_text="")
            fig.update_xaxes(title_text="Average salary change %")
            chart(fig, 430, "Which roles gained or lost the most pay after AI adoption.")
    with c2:
        if has(v, "Industry", "AI_Adoption_Level"):
            ct = pd.crosstab(v["Industry"], v["AI_Adoption_Level"]).reindex(columns=cat_order("AI_Adoption_Level"))
            fig = px.imshow(ct, text_auto=True, color_continuous_scale=["#EEF2FF", INDIGO], aspect="auto",
                            title="4. Number of employees by industry and AI adoption level (heatmap)")
            fig.update_layout(coloraxis_showscale=False)
            chart(fig, 430, "Amounts shown as colour intensity: darker cells hold more employees.")

    st.divider()
    # ── 4.3 Histograms and density plots ───────────────────────────────────────
    section("4.3  Visualizing distributions: histograms and density plots")
    var = st.selectbox("Variable", nums4, key="dist_var")
    c1, c2 = st.columns(2, gap="large")
    s4 = v[var].dropna()
    with c1:
        bins = st.slider("Number of bins (bin width)", 5, 60, 20, key="bins")
        fig = px.histogram(s4.to_frame(), x=var, nbins=bins, color_discrete_sequence=[INDIGO],
                           title=f"5. Histogram of {var} ({bins} bins)")
        fig.update_traces(marker_line_color="white", marker_line_width=1)
        fig.update_yaxes(title_text="Number of employees")
        chart(fig, 380, "Too few bins hide detail; too many bins make the shape noisy. Try the slider.")
    with c2:
        bw = st.slider("KDE bandwidth multiplier", 0.2, 3.0, 1.0, 0.1, key="bw")
        fig = px.histogram(s4.to_frame(), x=var, nbins=bins, histnorm="probability density",
                           color_discrete_sequence=["#C7D2FE"], title=f"6. Density plot (KDE) of {var}")
        xs, ys = kde_curve(s4, bw)
        xs1, ys1 = kde_curve(s4, 1.0)
        fig.add_trace(go.Scatter(x=xs1, y=ys1, mode="lines", name="Default bandwidth",
                                 line=dict(color=SLATE, dash="dot", width=2)))
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", name=f"Bandwidth x{bw}",
                                 line=dict(color=INDIGO, width=3)))
        fig.update_yaxes(title_text="Density")
        chart(fig, 380, f"Skewness {stats.skew(s4):.2f}, kurtosis {stats.kurtosis(s4):.2f}. "
                        "A smaller bandwidth gives a wavier curve; a larger one smooths it out.")

    st.divider()
    # ── 4.4 ECDF and Q-Q plots ─────────────────────────────────────────────────
    section("4.4  Empirical cumulative distribution (ECDF) and Q-Q plots")
    c1, c2 = st.columns(2, gap="large")
    with c1:
        thr = st.slider(f"Threshold for {var}", float(s4.min()), float(s4.max()), float(s4.median()), key="thr")
        grp = "AI_Adoption_Level" if "AI_Adoption_Level" in v else None
        e = v.dropna(subset=[var])
        fig = px.ecdf(e, x=var, color=grp, color_discrete_map=LEVEL_COLORS,
                      category_orders={grp: cat_order(grp)} if grp else None,
                      title=f"7. ECDF of {var}" + (" by AI adoption level" if grp else ""))
        fig.add_vline(x=thr, line_dash="dash", line_color=ROSE)
        fig.update_yaxes(title_text="Cumulative proportion", range=[0, 1.03])
        share = (s4 <= thr).mean()
        chart(fig, 400, f"{share:.1%} of employees have {var} at or below {thr:,.2f}. "
                        "A curve further right means higher values in that group.")
    with c2:
        (osm, osr), (slope, intercept, r) = stats.probplot(s4, dist="norm")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=osm, y=osr, mode="markers", name="Observed quantiles",
                                 marker=dict(color=INDIGO, size=6, opacity=0.7)))
        fig.add_trace(go.Scatter(x=osm, y=slope * osm + intercept, mode="lines", name="Normal reference line",
                                 line=dict(color=ROSE, width=2)))
        fig.update_layout(title=f"8. Normal Q-Q plot of {var}")
        fig.update_xaxes(title_text="Theoretical normal quantiles")
        fig.update_yaxes(title_text="Observed quantiles")
        chart(fig, 400 + 60, f"Fit r = {r:.3f}. Points on the line mean the data is close to normal; "
                             "curving away at the ends means heavy or light tails.")

    st.divider()
    # ── 4.5 Multiple distributions at the same time ────────────────────────────
    section("4.5  Visualizing multiple distributions at the same time")
    gcol = st.selectbox("Compare groups by", cats4, key="grp4")
    order = cat_order(gcol)
    c1, c2 = st.columns(2, gap="large")
    with c1:
        fig = go.Figure()
        for i, lvl in enumerate(order):
            x = v.loc[v[gcol].astype(str) == lvl, var].dropna()
            xs, ys = kde_curve(x)
            if len(xs):
                fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", name=lvl, fill="tozeroy", opacity=0.5,
                                         line=dict(width=2.5, color=PALETTE[i % len(PALETTE)])))
        fig.update_layout(title=f"9. Overlapping density plots of {var} by {gcol}")
        fig.update_xaxes(title_text=var)
        fig.update_yaxes(title_text="Density")
        chart(fig, 400, "Each group is normalised separately, so shapes can be compared even when group "
                        "sizes differ.")
    with c2:
        fig = px.histogram(v.dropna(subset=[var]), x=var, color=gcol, barmode="overlay", opacity=0.55,
                           histnorm="percent", nbins=bins, category_orders={gcol: order},
                           color_discrete_sequence=PALETTE,
                           title=f"10. Overlapping histograms of {var} by {gcol}")
        fig.update_yaxes(title_text="% of group")
        chart(fig, 400, "Overlapping histograms show where groups overlap; with many groups they get "
                        "cluttered, which is why the next section uses box, violin and ridgeline plots.")

    st.divider()
    # ── 4.6 Many distributions at once ─────────────────────────────────────────
    section("4.6  Visualizing many distributions at once")
    c1, c2 = st.columns(2, gap="large")
    with c1:
        fig = px.box(v, x=gcol, y=var, color=gcol, points="outliers", category_orders={gcol: order},
                     color_discrete_sequence=PALETTE, title=f"11. Box plot of {var} by {gcol}")
        fig.update_layout(showlegend=False)
        fig.update_xaxes(title_text="")
        chart(fig, 420, "Box = middle 50% (IQR), line = median, whiskers = 1.5 x IQR, dots = outliers.")
    with c2:
        fig = px.violin(v, x=gcol, y=var, color=gcol, box=True, points=False, category_orders={gcol: order},
                        color_discrete_sequence=PALETTE, title=f"12. Violin plot of {var} by {gcol}")
        fig.update_layout(showlegend=False)
        fig.update_xaxes(title_text="")
        chart(fig, 420, "The width shows where values are concentrated; reveals two peaks (bimodal) "
                        "that a box plot would hide.")
    c1, c2 = st.columns(2, gap="large")
    with c1:
        sample = v.dropna(subset=[var])
        if len(sample) > 1500:
            sample = sample.sample(1500, random_state=1)
        fig = px.strip(sample, x=gcol, y=var, color=gcol, category_orders={gcol: order},
                       color_discrete_sequence=PALETTE, title=f"13. Strip chart with jitter: {var} by {gcol}")
        fig.update_traces(jitter=0.45, marker=dict(size=5, opacity=0.6))
        fig.update_layout(showlegend=False)
        fig.update_xaxes(title_text="")
        chart(fig, 420, "Every employee is a dot; random sideways jitter avoids overplotting."
                        + (" (Random sample of 1,500 rows.)" if len(v) > 1500 else ""))
    with c2:
        fig = go.Figure()
        for i, lvl in enumerate(order):
            x = v.loc[v[gcol].astype(str) == lvl, var].dropna()
            if len(x) > 2:
                fig.add_trace(go.Violin(x=x, name=lvl, side="positive", orientation="h", width=1.8,
                                        line_color=PALETTE[i % len(PALETTE)], points=False,
                                        meanline_visible=True))
        fig.update_layout(title=f"14. Ridgeline plot of {var} by {gcol}", showlegend=False, violingap=0)
        fig.update_xaxes(title_text=var)
        chart(fig, 420, "Stacked density curves (ridgelines) make it easy to see how the distribution shifts "
                        "from group to group.")

    st.divider()
    # ── 4.7 Associations among quantitative variables ──────────────────────────
    section("4.7  Visualizing associations among two or more quantitative variables")
    c1, c2 = st.columns(2, gap="large")
    with c1:
        if has(v, "Years_Experience", "Salary_After_AI"):
            sd = v.dropna(subset=["Years_Experience", "Salary_After_AI"])
            color = "AI_Adoption_Level" if "AI_Adoption_Level" in sd else None
            fig = px.scatter(sd, x="Years_Experience", y="Salary_After_AI", color=color, opacity=0.65,
                             color_discrete_map=LEVEL_COLORS,
                             category_orders={color: cat_order(color)} if color else None,
                             title="15. Experience vs salary after AI, with OLS fit and 95% confidence band")
            x, y = sd["Years_Experience"].to_numpy(float), sd["Salary_After_AI"].to_numpy(float)
            note = ""
            if len(x) > 2 and np.ptp(x) > 0:
                res = stats.linregress(x, y)
                xs = np.linspace(x.min(), x.max(), 100)
                ys = res.intercept + res.slope * xs
                n = len(x)
                resid_se = np.sqrt(np.sum((y - (res.intercept + res.slope * x)) ** 2) / (n - 2))
                se_fit = resid_se * np.sqrt(1 / n + (xs - x.mean()) ** 2 / np.sum((x - x.mean()) ** 2))
                t = stats.t.ppf(0.975, n - 2)
                fig.add_trace(go.Scatter(x=np.r_[xs, xs[::-1]], y=np.r_[ys + t * se_fit, (ys - t * se_fit)[::-1]],
                                         fill="toself", fillcolor="rgba(39,71,199,0.18)", line=dict(width=0),
                                         hoverinfo="skip", name="95% CI"))
                fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color="#0F172A", width=2.5),
                                         name="OLS fit"))
                note = (f"Slope ${res.slope:,.0f} per year of experience, r = {res.rvalue:.2f}, "
                        f"R² = {res.rvalue ** 2:.2f}, p = {res.pvalue:.2g} (scipy.stats.linregress).")
            fig.update_yaxes(tickprefix="$", tickformat=",.0f")
            chart(fig, 440, note)
    with c2:
        dims = [c for c in ["Age", "Years_Experience", "Salary_After_AI", "Productivity_Change_Pct"] if c in v]
        if len(dims) >= 3:
            sm = v.dropna(subset=dims)
            if len(sm) > 1000:
                sm = sm.sample(1000, random_state=1)
            col = "Job_Status" if "Job_Status" in sm else None
            fig = px.scatter_matrix(sm, dimensions=dims, color=col, color_discrete_map=STATUS_COLORS,
                                    labels={d: d.replace("_", " ").replace("Productivity Change Pct", "Productivity %")
                                            .replace("Salary After AI", "Salary after") for d in dims},
                                    title="16. Scatter-plot matrix of four numeric variables")
            fig.update_traces(diagonal_visible=False, marker=dict(size=3.5, opacity=0.55), showupperhalf=False)
            fig.update_layout(font=dict(size=10))
            chart(fig, 440, "Each panel is a pair of variables: a quick way to scan many associations at once.")

    st.divider()
    # ── 4.8 Visualizing uncertainty ────────────────────────────────────────────
    section("4.8  Visualizing uncertainty")
    c1, c2 = st.columns(2, gap="large")
    with c1:
        rows = []
        for lvl in order:
            x = v.loc[v[gcol].astype(str) == lvl, var].dropna()
            if len(x) > 1:
                ci = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
                rows.append({gcol: lvl, "Mean": x.mean(), "CI": ci, "n": len(x)})
        u = pd.DataFrame(rows)
        if not u.empty:
            fig = px.scatter(u, x=gcol, y="Mean", error_y="CI", color=gcol, color_discrete_sequence=PALETTE,
                             category_orders={gcol: order}, title=f"17. Mean {var} by {gcol} with 95% confidence intervals")
            fig.update_traces(marker=dict(size=12), error_y=dict(thickness=2, width=8))
            fig.update_layout(showlegend=False)
            fig.update_xaxes(title_text="")
            fig.update_yaxes(title_text=f"Mean {var}")
            chart(fig, 400, "Dots are group means; bars show the 95% confidence interval. "
                            "Bars that don't overlap suggest a real difference between groups.")
    with c2:
        x = s4.to_numpy(float)
        rng = np.random.default_rng(0)
        boots = np.array([rng.choice(x, len(x), replace=True).mean() for _ in range(1000)])
        lo, hi = np.percentile(boots, [2.5, 97.5])
        fig = px.histogram(pd.DataFrame({"Bootstrap mean": boots}), x="Bootstrap mean", nbins=40,
                           color_discrete_sequence=["#9DB0EA"],
                           title=f"18. Bootstrap distribution of the mean {var} (1,000 resamples)")
        fig.add_vrect(x0=lo, x1=hi, fillcolor=INDIGO, opacity=0.12, line_width=0)
        fig.add_vline(x=x.mean(), line_color="#0F172A", line_width=2)
        fig.update_yaxes(title_text="Resamples")
        fig.update_traces(marker_line_color="white", marker_line_width=1)
        chart(fig, 400, f"Sample mean {x.mean():,.2f}; shaded band = 95% bootstrap interval "
                        f"[{lo:,.2f}, {hi:,.2f}]. Shows how much the mean could vary between samples.")

    st.divider()
    # ── 4.9 Visualizing proportions ────────────────────────────────────────────
    section("4.9  Visualizing proportions")
    c1, c2 = st.columns(2, gap="large")
    with c1:
        if "Job_Status" in v:
            js = v["Job_Status"].value_counts().reindex(cat_order("Job_Status")).reset_index()
            js.columns = ["Job_Status", "Employees"]
            fig = px.pie(js, names="Job_Status", values="Employees", hole=0.45, color="Job_Status",
                         color_discrete_map=STATUS_COLORS, title="19. Overall job status after AI (donut chart)")
            fig.update_traces(textinfo="percent+label", textfont=dict(color="white", size=13),
                              marker=dict(line=dict(color="white", width=2)))
            chart(fig, 400, "Parts of a whole: the share of all employees whose job stayed the same, "
                            "changed or was replaced.")
    with c2:
        if has(v, "Automation_Risk", "Job_Status"):
            prop = (pd.crosstab(v["Automation_Risk"], v["Job_Status"], normalize="index") * 100).reset_index()
            prop = prop.melt(id_vars="Automation_Risk", var_name="Job_Status", value_name="Share (%)")
            fig = px.bar(prop, x="Automation_Risk", y="Share (%)", color="Job_Status",
                         category_orders={"Automation_Risk": cat_order("Automation_Risk"),
                                          "Job_Status": cat_order("Job_Status")},
                         color_discrete_map=STATUS_COLORS, text=prop["Share (%)"].round(1).astype(str) + "%",
                         title="20. Job status share by automation risk (100% stacked bars)")
            fig.update_layout(barmode="stack", yaxis_range=[0, 100])
            fig.update_traces(textfont_color="white")
            chart(fig, 400, "Stacked bars compare proportions across groups: replacement rises "
                            "with automation risk.")
    c1, c2 = st.columns(2, gap="large")
    with c1:
        if has(v, "Automation_Risk", "Job_Status"):
            cnt = v.groupby(["Automation_Risk", "Job_Status"]).size().reset_index(name="Employees")
            fig = px.bar(cnt, x="Automation_Risk", y="Employees", color="Job_Status", barmode="group",
                         text="Employees", color_discrete_map=STATUS_COLORS,
                         category_orders={"Automation_Risk": cat_order("Automation_Risk"),
                                          "Job_Status": cat_order("Job_Status")},
                         title="21. Job status counts by automation risk (side-by-side bars)")
            chart(fig, 420, "Side-by-side bars show actual counts, so individual categories are easier "
                            "to compare than in stacked bars.")
    with c2:
        if has(v, "Industry", "Job_Status"):
            sb = v.groupby(["Industry", "Job_Status"]).size().reset_index(name="Employees")
            fig = px.sunburst(sb, path=["Industry", "Job_Status"], values="Employees", color="Job_Status",
                              color_discrete_map={**STATUS_COLORS, "(?)": "#CBD5E1"},
                              title="22. Nested proportions: industry, then job status (sunburst)")
            fig.update_traces(insidetextfont=dict(color="white"), marker=dict(line=dict(color="white", width=1)))
            chart(fig, 420, "Inner ring = each industry's share of employees; outer ring = how each "
                            "industry splits by job status.")

# ══════════════════════════════════════════════════════════════════════════════
# UNIT 5 — Getting started with pandas
# ══════════════════════════════════════════════════════════════════════════════
def code(text):
    st.code(text.strip("\n"), language="python")


if unit_idx == 4:
    p = df.copy()

    # 5.1 Arrays and vectorised computation
    section("5.1  Arrays and vectorised computation",
            "The same calculation (salary change %) done with a Python loop and with one NumPy expression.")
    if has(p, "Salary_Before_AI", "Salary_After_AI"):
        import time
        before_arr = p["Salary_Before_AI"].to_numpy(float)
        after_arr = p["Salary_After_AI"].fillna(p["Salary_After_AI"].mean()).to_numpy(float)
        reps = 200
        t0 = time.perf_counter()
        for _ in range(reps):
            loop_res = [(a - b) / b * 100 for a, b in zip(after_arr, before_arr)]
        t_loop = (time.perf_counter() - t0) / reps * 1000
        t0 = time.perf_counter()
        for _ in range(reps):
            vec_res = (after_arr - before_arr) / before_arr * 100
        t_vec = (time.perf_counter() - t0) / reps * 1000
        c1, c2 = st.columns(2, gap="large")
        with c1:
            code("""
before = df["Salary_Before_AI"].to_numpy()   # NumPy array
after  = df["Salary_After_AI"].to_numpy()

# Python loop: one element at a time
loop = [(a - b) / b * 100 for a, b in zip(after, before)]

# Vectorised: whole array in one expression
vec = (after - before) / before * 100""")
            st.markdown(f"Array shape **{before_arr.shape}**, dtype **{before_arr.dtype}**. Results identical: "
                        f"**{np.allclose(loop_res, vec_res)}**. Vectorised is **{t_loop / max(t_vec, 1e-9):,.0f}x "
                        f"faster**.")
        with c2:
            tm = pd.DataFrame({"Method": ["Python loop", "NumPy vectorised"], "Time (ms)": [t_loop, t_vec]})
            fig = px.bar(tm, x="Method", y="Time (ms)", text=tm["Time (ms)"].round(3), color="Method",
                         color_discrete_map={"Python loop": AMBER, "NumPy vectorised": EMERALD},
                         title=f"Time per run on {len(before_arr):,} rows")
            fig.update_layout(showlegend=False)
            fig.update_xaxes(title_text="")
            chart(fig, 320)

    st.divider()
    # 5.2 pandas data structures
    section("5.2  pandas data structures: Series and DataFrame",
            "A DataFrame is a table of columns; each column is a Series sharing the same index.")
    c1, c2 = st.columns(2, gap="large")
    with c1:
        info = pd.DataFrame({"Column": p.columns, "dtype": [str(t) for t in p.dtypes],
                             "Non-null": p.notna().sum().to_numpy(),
                             "Memory (KB)": (p.memory_usage(deep=True, index=False) / 1024).round(1).to_numpy()})
        st.markdown(f"**DataFrame** `df.shape` = {p.shape}, index = `{type(p.index).__name__}`")
        st.dataframe(info, hide_index=True, height=300, **STRETCH)
    with c2:
        scol = st.selectbox("Pick a column to view as a Series", list(p.columns), index=min(2, p.shape[1] - 1))
        ser = p[scol]
        st.markdown(f"**Series** `df['{scol}']`: name = `{ser.name}`, dtype = `{ser.dtype}`, length = {len(ser)}")
        code(f"""
df.loc[{p.index[0]}, "{scol}"]   # by label  -> {fmt(p.loc[p.index[0], scol])}
df.iloc[0, {list(p.columns).index(scol)}]           # by position -> {fmt(p.iloc[0, list(p.columns).index(scol)])}""")
        st.code(str(ser.head(6)), language=None)

    st.divider()
    # 5.3 Essential functionality + 5.4 summarizing
    section("5.3  Essential functionality: sorting, ranking, filtering and apply()")
    numeric5 = num_cols(p)
    c1, c2, c3 = st.columns([2, 1, 2])
    sort_col = c1.selectbox("Sort by", numeric5, index=numeric5.index("Salary_After_AI") if "Salary_After_AI" in numeric5 else 0)
    asc = c2.radio("Order", ["Descending", "Ascending"], horizontal=False) == "Ascending"
    query = c3.text_input("Filter with df.query()", value="Years_Experience >= 10" if "Years_Experience" in p else "")
    try:
        q = p.query(query) if query.strip() else p
        qerr = ""
    except Exception as ex:
        q, qerr = p, str(ex)
    out = q.sort_values(sort_col, ascending=asc).head(10).copy()
    out.insert(0, f"Rank ({sort_col})", q[sort_col].rank(ascending=asc, method="min").loc[out.index].astype("Int64"))
    if "Salary_After_AI" in out:
        out["Salary_Band (apply)"] = out["Salary_After_AI"].apply(
            lambda s: "High" if s >= 100_000 else ("Medium" if s >= 60_000 else "Low") if pd.notna(s) else None)
    if qerr:
        st.warning(f"Query error: {qerr}")
    st.caption(f"{len(q):,} rows match the filter; showing the top 10.")
    st.dataframe(out, hide_index=True, **STRETCH)
    code(f"""df.query("{query}").sort_values("{sort_col}", ascending={asc}).head(10)
df["{sort_col}"].rank(ascending={asc}, method="min")
df["Salary_After_AI"].apply(lambda s: "High" if s >= 100_000 else "Medium" if s >= 60_000 else "Low")""")

    st.divider()
    section("5.4  Summarizing and computing descriptive statistics")
    c1, c2 = st.columns([3, 2], gap="large")
    with c1:
        st.markdown("**df.describe(include='all')**")
        st.dataframe(p.describe(include="all").T.astype(str), height=360, **STRETCH)
    with c2:
        vcol = st.selectbox("value_counts() of", text_cols(p), index=0)
        vc = p[vcol].value_counts(dropna=False).rename_axis(vcol).reset_index(name="Count")
        vc["Percent"] = (vc["Count"] / vc["Count"].sum() * 100).round(1)
        vc[vcol] = vc[vcol].map(fmt)
        st.dataframe(vc, hide_index=True, height=250, **STRETCH)
        st.caption(f"nunique() = {p[vcol].nunique()}, mode = {fmt(p[vcol].mode().iloc[0]) if p[vcol].notna().any() else '-'}")

    st.divider()
    # 5.5 Data loading, storage and file formats
    section("5.5  Data loading, storage and file formats",
            "The current dataset written to text and binary formats in memory, then read back with pandas.")
    import pickle
    import time
    fmt_rows, files = [], {}

    def bench(name, kind, write, read, mime, ext):
        try:
            t0 = time.perf_counter(); data = write(); tw = (time.perf_counter() - t0) * 1000
            t0 = time.perf_counter(); back = read(data); tr = (time.perf_counter() - t0) * 1000
            fmt_rows.append({"Format": name, "Type": kind, "Size (KB)": round(len(data) / 1024, 1),
                             "Write (ms)": round(tw, 1), "Read (ms)": round(tr, 1),
                             "Rows read back": str(len(back))})
            files[name] = (data, mime, ext)
        except Exception as ex:
            fmt_rows.append({"Format": name, "Type": kind, "Size (KB)": None, "Write (ms)": None,
                             "Read (ms)": None, "Rows read back": f"not available ({type(ex).__name__})"})

    bench("CSV", "Text", lambda: p.to_csv(index=False).encode(), lambda b: pd.read_csv(io.BytesIO(b)), "text/csv", "csv")
    bench("JSON (records)", "Text", lambda: p.to_json(orient="records").encode(),
          lambda b: pd.read_json(io.StringIO(b.decode()), orient="records"), "application/json", "json")
    bench("TSV", "Text", lambda: p.to_csv(index=False, sep="\t").encode(),
          lambda b: pd.read_csv(io.BytesIO(b), sep="\t"), "text/tab-separated-values", "tsv")

    def _parquet():
        buf = io.BytesIO(); p.to_parquet(buf, index=False); return buf.getvalue()
    bench("Parquet", "Binary", _parquet, lambda b: pd.read_parquet(io.BytesIO(b)), "application/octet-stream", "parquet")
    bench("Pickle", "Binary", lambda: pickle.dumps(p), lambda b: pickle.loads(b), "application/octet-stream", "pkl")

    def _excel():
        buf = io.BytesIO(); p.to_excel(buf, index=False); return buf.getvalue()
    bench("Excel (.xlsx)", "Binary", _excel, lambda b: pd.read_excel(io.BytesIO(b)),
          "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", "xlsx")

    fr = pd.DataFrame(fmt_rows)
    c1, c2 = st.columns([3, 2], gap="large")
    with c1:
        st.dataframe(fr, hide_index=True, **STRETCH)
        dl = st.columns(3)
        for i, (name, (data, mime, ext)) in enumerate(files.items()):
            dl[i % 3].download_button(f"Download {name}", data=data, file_name=f"ai_job_market.{ext}",
                                      mime=mime, key=f"dl_{ext}", **STRETCH)
    with c2:
        ok = fr.dropna(subset=["Size (KB)"])
        fig = px.bar(ok, x="Format", y="Size (KB)", color="Type", text="Size (KB)",
                     color_discrete_map={"Text": AMBER, "Binary": INDIGO}, title="File size by format")
        fig.update_xaxes(title_text="")
        chart(fig, 340, "Binary formats such as Parquet are usually smaller and faster than text formats.")

    st.divider()
    # 5.6 Web APIs and web scraping, 5.7 databases
    section("5.6  Interacting with web APIs and web scraping",
            "Offline examples: a nested JSON response (like a web API returns) and an HTML table (like a web page).")
    sample_rec = p.head(3)
    api = [{"id": str(r.get("Employee_ID", i)),
            "job": {"industry": r.get("Industry"), "role": r.get("Job_Role")},
            "salary": {"before": r.get("Salary_Before_AI"), "after": r.get("Salary_After_AI")}}
           for i, r in sample_rec.to_dict("index").items()]
    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown("**API response (nested JSON)**")
        st.json(api, expanded=False)
        code("""import requests
resp = requests.get("https://api.example.com/employees")   # real API call
data = resp.json()
pd.json_normalize(data)            # flatten nested JSON into columns""")
        st.dataframe(pd.json_normalize(api), hide_index=True, **STRETCH)
    with c2:
        st.markdown("**Web scraping an HTML table**")
        html = (p.groupby("Industry").size().rename("Employees").reset_index().to_html(index=False)
                if "Industry" in p else "<table><tr><th>x</th></tr><tr><td>1</td></tr></table>")
        code("""tables = pd.read_html("https://example.com/page.html")   # or an HTML string
tables[0]          # every <table> on the page becomes a DataFrame""")
        try:
            st.dataframe(pd.read_html(io.StringIO(html))[0], hide_index=True, **STRETCH)
        except Exception as ex:
            st.info(f"pd.read_html needs the 'lxml' package ({type(ex).__name__}). "
                    "Install it with: python -m pip install lxml")
        with st.expander("View the HTML that was parsed"):
            st.code(html[:1200], language="html")

    st.divider()
    section("5.7  Interacting with databases (SQLite)",
            "The current dataset is loaded into an in-memory SQLite database with df.to_sql(), "
            "then queried with pd.read_sql().")
    import sqlite3
    con = sqlite3.connect(":memory:")
    p.to_sql("employees", con, index=False)
    presets = {
        "Average salary by industry": "SELECT Industry, COUNT(*) AS employees,\n       ROUND(AVG(Salary_Before_AI)) AS avg_before,\n       ROUND(AVG(Salary_After_AI)) AS avg_after\nFROM employees\nGROUP BY Industry\nORDER BY avg_after DESC;",
        "Replaced jobs by automation risk": "SELECT Automation_Risk, COUNT(*) AS replaced\nFROM employees\nWHERE Job_Status = 'Replaced'\nGROUP BY Automation_Risk;",
        "Top 10 salaries after AI": "SELECT Employee_ID, Industry, Job_Role, Salary_After_AI\nFROM employees\nORDER BY Salary_After_AI DESC\nLIMIT 10;",
    }
    c1, c2 = st.columns([2, 3], gap="large")
    with c1:
        preset = st.selectbox("Example query", list(presets))
        sql = st.text_area("SQL", presets[preset], height=170, key=f"sql_{preset}")
    with c2:
        try:
            st.dataframe(pd.read_sql(sql, con), hide_index=True, **STRETCH)
        except Exception as ex:
            st.warning(f"SQL error: {ex}")
    con.close()

    st.divider()
    # 5.8 Data cleaning & string manipulation
    section("5.8  Data cleaning and string manipulation", "Vectorised string methods with the .str accessor.")
    if "Job_Role" in p:
        c1, c2 = st.columns([1, 2], gap="large")
        with c1:
            term = st.text_input("Search Job_Role with .str.contains()", "analyst")
            op = st.selectbox("String operation", ["str.upper()", "str.lower()", "str.len()",
                                                    "str.split().str[0]  (first word)",
                                                    "str.replace(' ', '_')", "str.extract(r'(\\w+)$')  (last word)"])
        roles = p["Job_Role"].astype(str)
        ops = {
            "str.upper()": roles.str.upper(), "str.lower()": roles.str.lower(), "str.len()": roles.str.len(),
            "str.split().str[0]  (first word)": roles.str.split().str[0],
            "str.replace(' ', '_')": roles.str.replace(" ", "_", regex=False),
            "str.extract(r'(\\w+)$')  (last word)": roles.str.extract(r"(\w+)$")[0],
        }
        mask = roles.str.contains(term, case=False, na=False) if term else pd.Series(True, index=roles.index)
        res = pd.DataFrame({"Job_Role": roles, f"Result of {op.split('  ')[0]}": ops[op]})[mask].drop_duplicates()
        with c2:
            st.caption(f"{int(mask.sum()):,} rows contain '{term}'. Unique results shown below.")
            st.dataframe(res, hide_index=True, **STRETCH)

    st.divider()
    # 5.9 Hierarchical indexing, 5.10 combining & merging, 5.11 reshaping & pivoting
    section("5.9  Data wrangling: hierarchical indexing (MultiIndex)")
    if has(p, "Industry", "Job_Status"):
        mi = p.groupby(["Industry", "Job_Status"]).size()
        c1, c2 = st.columns(2, gap="large")
        with c1:
            code('s = df.groupby(["Industry", "Job_Status"]).size()\n# a Series with a 2-level index')
            st.code(str(mi.head(12)), language=None)
        with c2:
            pick = st.selectbox("Select one outer level with s.loc[...] / s.xs()", list(mi.index.levels[0]))
            code(f's.loc["{pick}"]   # inner level only\ns.unstack()   # inner level -> columns')
            st.dataframe(mi.loc[pick].rename("Employees").reset_index(), hide_index=True, **STRETCH)
        st.dataframe(mi.unstack(fill_value=0), **STRETCH)

    st.divider()
    section("5.10  Combining and merging datasets",
            "A small lookup table of sector types is merged onto the data; the join type changes the result.")
    if "Industry" in p:
        inds = sorted(p["Industry"].dropna().unique())
        sector_map = {"IT & Software": "Technology", "IT": "Technology", "Finance": "Services",
                      "Healthcare": "Public & Health", "Education": "Public & Health",
                      "Manufacturing": "Industrial", "Retail": "Services", "Marketing": "Services"}
        # Lookup deliberately misses one industry and adds one extra, so join types give different results
        lookup = pd.DataFrame({"Industry": inds[:-1] + ["Agriculture"],
                               "Sector": [sector_map.get(i, "Other") for i in inds[:-1]] + ["Primary"]})
        c1, c2 = st.columns([1, 2], gap="large")
        with c1:
            st.markdown("**Lookup table**")
            st.dataframe(lookup, hide_index=True, **STRETCH)
            how = st.radio("Join type (how=)", ["inner", "left", "right", "outer"], horizontal=True)
        with c2:
            left = p.groupby("Industry").size().rename("Employees").reset_index()
            merged = pd.merge(left, lookup, on="Industry", how=how, indicator=True)
            code(f'pd.merge(industry_counts, lookup, on="Industry", how="{how}", indicator=True)')
            st.dataframe(merged, hide_index=True, **STRETCH)
            st.caption(f"'{inds[-1]}' has no match in the lookup and 'Agriculture' has no employees: "
                       "watch which rows appear for each join type. pd.concat() stacks DataFrames instead.")

    st.divider()
    section("5.11  Reshaping and pivoting", "pivot_table() makes a wide summary; melt() turns it back into long format.")
    cat5 = [c for c in ["Industry", "AI_Adoption_Level", "Automation_Risk", "Job_Status", "Education_Level",
                        "Experience_Tier"] if c in p]
    if len(cat5) >= 2 and numeric5:
        c1, c2, c3, c4 = st.columns(4)
        pi = c1.selectbox("Rows (index)", cat5, index=0)
        pc = c2.selectbox("Columns", [c for c in cat5 if c != pi], index=0)
        pv = c3.selectbox("Values", numeric5, index=numeric5.index("Salary_After_AI") if "Salary_After_AI" in numeric5 else 0)
        pf = c4.selectbox("aggfunc", ["mean", "median", "count", "sum", "max", "min"])
        pt = pd.pivot_table(p, index=pi, columns=pc, values=pv, aggfunc=pf)
        pt = pt.reindex(columns=order_for(pt.columns, LEVEL_ORDER + STATUS_ORDER + TIER_LABELS))
        c1, c2 = st.columns([3, 2], gap="large")
        with c1:
            code(f'pd.pivot_table(df, index="{pi}", columns="{pc}", values="{pv}", aggfunc="{pf}")')
            st.dataframe(pt.style.format("{:,.1f}"), **STRETCH)
        with c2:
            long = pt.reset_index().melt(id_vars=pi, var_name=pc, value_name=f"{pf}({pv})")
            code(f'wide.reset_index().melt(id_vars="{pi}")   # back to long format')
            st.dataframe(long, hide_index=True, height=260, **STRETCH)
