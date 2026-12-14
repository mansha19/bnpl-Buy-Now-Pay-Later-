import os
import html
import math
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ============================================================
# BNPL Risk Desk | live default-risk dashboard
# Same saved model, scaler and feature engineering as the notebook.
# ============================================================

st.set_page_config(page_title="BNPL Risk Desk", page_icon="💳", layout="wide",
                   initial_sidebar_state="expanded")

# ---------- Design tokens ----------
INK, MUTED, BG, LINE = "#121735", "#565F82", "#E9EEFA", "#DCE1F2"
PRI, PRI2 = "#4F46E5", "#8B5CF6"
SAFE, WATCH, RISK = "#10B981", "#F59E0B", "#EF4444"
GRAD = {"low": ("#0E9F8E", "#34D399"), "mid": ("#F59E0B", "#FB923C"), "high": ("#EF4444", "#FF7A59")}


# ---------- Model ----------
@st.cache_resource
def load_model_artifacts():
    return joblib.load("bnpl_model.joblib")

try:
    saved = load_model_artifacts()
    model, scaler = saved["model"], saved["scaler"]
    columns, cont_cols = saved["columns"], saved["cont_cols"]
    cutoff, model_name = float(saved["cutoff"]), str(saved["model_name"])
except FileNotFoundError:
    st.error("`bnpl_model.joblib` was not found. Put it in the same folder as `app.py`.")
    st.stop()
except Exception as exc:
    st.error(f"Unable to load the saved model: {exc}")
    st.stop()

providers = [c.replace("bnpl_provider_", "") for c in columns if c.startswith("bnpl_provider_")]
connections = [c.replace("connection_type_", "") for c in columns if c.startswith("connection_type_")]
if not providers or not connections:
    st.error("The saved model does not contain provider or connection categories.")
    st.stop()


def predict_risk(credit_score, annual_income, checkout_time, provider, connection):
    new = pd.DataFrame(0, index=[0], columns=columns)
    new["credit_score"] = credit_score
    new["annual_income"] = annual_income
    new["checkout_time_seconds"] = checkout_time
    new["low_credit_flag"] = int(credit_score < 580)
    new["is_vpn"] = int(connection == "VPN")
    new["vpn_and_low_credit"] = new["is_vpn"] * new["low_credit_flag"]
    new["fast_checkout_flag"] = int(checkout_time <= 15)
    new["bnpl_provider_" + provider] = 1
    new["connection_type_" + connection] = 1
    new[cont_cols] = scaler.transform(new[cont_cols])
    return float(model.predict_proba(new)[0, 1])


def band(score):
    if score >= cutoff:
        return "High risk", "high", RISK, "Send for manual review before approving."
    if score >= cutoff / 2:
        return "Medium risk", "mid", WATCH, "Below the cut-off. Approve with a closer look."
    return "Low risk", "low", SAFE, "Standard approval path."


# ---------- Small helpers ----------
def esc(v):
    return html.escape(str(v))


def H(s):
    return "".join(line.strip() for line in s.strip().splitlines())


def md(s):
    st.markdown(H(s), unsafe_allow_html=True)


def credit_tier(c):
    if c < 580: return "Poor", RISK
    if c < 670: return "Fair", WATCH
    if c < 740: return "Good", SAFE
    return "Excellent", SAFE


def mix(c1, c2, t):
    a = [int(c1[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(c2[i:i + 2], 16) for i in (1, 3, 5)]
    return "#%02x%02x%02x" % tuple(round(a[i] + (b[i] - a[i]) * t) for i in range(3))


def ring(frac, label, sub, size=150, fg="#fff", track="rgba(255,255,255,.28)", txt="#fff"):
    R = 54
    C = 2 * math.pi * R
    frac = min(max(frac, 0.0), 1.0)
    return (f'<svg width="{size}" height="{size}" viewBox="0 0 140 140" role="img" aria-label="{esc(sub)}">'
            f'<circle cx="70" cy="70" r="{R}" fill="none" stroke="{track}" stroke-width="13"/>'
            f'<circle cx="70" cy="70" r="{R}" fill="none" stroke="{fg}" stroke-width="13" stroke-linecap="round" '
            f'stroke-dasharray="{frac * C:.1f} {C:.1f}" transform="rotate(-90 70 70)"/>'
            f'<text x="70" y="74" text-anchor="middle" font-size="28" font-weight="800" fill="{txt}">{label}</text>'
            f'<text x="70" y="92" text-anchor="middle" font-size="10.5" font-weight="600" fill="{txt}" opacity=".95">{esc(sub)}</text></svg>')


def bar_rows(df, key, overall, order=None):
    d = df.set_index(key).loc[order].reset_index() if order else df.sort_values("rate", ascending=False)
    mx = max(float(d["rate"].max()), 1e-9) * 1.15
    rows = ""
    for _, r in d.iterrows():
        hi = r["rate"] > overall
        bg = "linear-gradient(90deg,#EF4444,#FF7A59)" if hi else f"linear-gradient(90deg,{PRI},{PRI2})"
        rows += (f'<div class="brow" title="{int(r["n"]):,} purchases"><div class="bl">{esc(r[key])}</div>'
                 f'<div class="btrack"><div class="bfill" style="width:{r["rate"] / mx * 100:.1f}%;background:{bg}"></div></div>'
                 f'<div class="bval">{r["rate"]:.1f}%</div></div>')
    return rows


def legend(overall):
    return (f'<div class="legend"><span><i style="background:{PRI}"></i>At or below average ({overall:.1f}%)</span>'
            f'<span><i style="background:{RISK}"></i>Above average</span></div>')


def col_chart(labels, vals, overall, w=620, h=250):
    pb, pt, pl = 34, 26, 10
    mx = max(max(vals), overall) * 1.2 or 1
    bw = (w - 2 * pl) / len(vals)
    out = (f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="Default rate by credit score">'
           f'<defs><linearGradient id="gi" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="{PRI2}"/>'
           f'<stop offset="1" stop-color="{PRI}"/></linearGradient><linearGradient id="gr" x1="0" y1="0" x2="0" y2="1">'
           f'<stop offset="0" stop-color="#FF7A59"/><stop offset="1" stop-color="#EF4444"/></linearGradient></defs>')
    ya = h - pb - (h - pb - pt) * overall / mx
    out += f'<line x1="0" x2="{w}" y1="{ya:.1f}" y2="{ya:.1f}" stroke="{MUTED}" stroke-dasharray="5 5" opacity=".6"/>'
    for i, (l, v) in enumerate(zip(labels, vals)):
        bh = (h - pb - pt) * v / mx
        x, y = pl + i * bw + bw * .17, h - pb - bh
        fill = "url(#gr)" if v > overall else "url(#gi)"
        out += (f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw * .66:.1f}" height="{max(bh, 2):.1f}" rx="9" fill="{fill}"/>'
                f'<text x="{x + bw * .33:.1f}" y="{y - 8:.1f}" text-anchor="middle" font-size="16" font-weight="800" fill="{INK}">{v:.1f}%</text>'
                f'<text x="{x + bw * .33:.1f}" y="{h - 12}" text-anchor="middle" font-size="14" fill="{MUTED}">{esc(l)}</text>')
    return out + "</svg>"


def grouped_rate(data, key):
    g = data.groupby(key, observed=True, dropna=False)["default_flag"].agg(["mean", "size"]).reset_index()
    g.columns = [key, "rate", "n"]
    g["rate"] *= 100
    g[key] = g[key].astype(str)
    return g


def card(inner, title=None, sub=None, extra=""):
    t = f'<div class="ct">{title}</div>' if title else ""
    s = f'<div class="cs">{sub}</div>' if sub else '<div style="height:12px"></div>' if title else ""
    return f'<div class="ui card {extra}">{t}{s}{inner}</div>'


def top(title, sub):
    md(f'<div class="ui top"><div><div class="t">{title}</div><div class="s">{sub}</div></div>'
       f'<div class="chips"><span class="chip">Model <b>{esc(model_name)}</b></span>'
       f'<span class="chip">Cut-off <b>{cutoff * 100:.1f}%</b></span><span class="chip">Sample data</span></div></div>')


# ---------- Presets and state ----------
PRESETS = {
    "Custom customer": {"credit": 650, "income": 60000, "checkout": 60, "provider": providers[0], "connection": connections[0]},
    "Safe customer": {"credit": 720, "income": 85000, "checkout": 75, "provider": "Affirm", "connection": "WiFi"},
    "Risky customer": {"credit": 520, "income": 32000, "checkout": 10, "provider": "Afterpay", "connection": "VPN"},
}
KEYS = {"credit_input": "credit", "income_input": "income", "checkout_input": "checkout",
        "provider_input": "provider", "connection_input": "connection"}


def fix(p):
    p = dict(p)
    p["provider"] = p["provider"] if p["provider"] in providers else providers[0]
    p["connection"] = p["connection"] if p["connection"] in connections else connections[0]
    return p


def apply_preset():
    p = fix(PRESETS[st.session_state["preset"]])
    for k, pk in KEYS.items():
        st.session_state[k] = p[pk]


ss = st.session_state
ss.setdefault("history", [])
ss.setdefault("preset", "Custom customer")
prof = ss.setdefault("_profile", fix(PRESETS["Custom customer"]))
for k, pk in KEYS.items():
    if k not in ss:
        ss[k] = prof[pk]

NAV = {"Assess": "🔍  Assess customer", "Portfolio": "📊  Portfolio insights", "History": "🕘  History"}

# ---------- Styling ----------
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
:root { color-scheme: light !important; }
html, body, .stApp, .ui, button, input { font-family:'Plus Jakarta Sans',sans-serif !important; }
.stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] { background:__BG__ !important; }
[data-testid="stHeader"] { background:transparent !important; }
#MainMenu, footer { visibility:hidden; }
.block-container { max-width:1280px; padding:1.5rem 2rem 3rem !important; }

.ui { color:__INK__; }
.ui * { color:inherit; box-sizing:border-box; }

/* Sidebar */
[data-testid="stSidebar"], [data-testid="stSidebar"] > div:first-child { background:#fff !important; }
[data-testid="stSidebar"] { border-right:1px solid __LINE__; }
.brand { display:flex; align-items:center; gap:12px; margin:2px 0 18px; }
.logo { width:42px; height:42px; border-radius:13px; display:grid; place-items:center; font-size:20px;
  background:linear-gradient(135deg,__PRI__,__PRI2__); box-shadow:0 8px 18px rgba(79,70,229,.35); }
.brand b { display:block; font-size:1.05rem; font-weight:800; }
.brand span { font-size:.76rem; color:__MUTED__; }
.side-label { font-size:.76rem; font-weight:700; color:__MUTED__; margin:18px 0 4px; }
.model-card { margin-top:18px; border-radius:18px; padding:16px 18px; color:#fff;
  background:linear-gradient(135deg,__PRI__,#7C5CFF); }
.model-card * { color:#fff !important; }
.model-card .k { font-size:.72rem; opacity:.8; } .model-card .v { font-weight:800; margin-bottom:8px; }

[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] { gap:4px; }
[data-testid="stSidebar"] label[data-baseweb="radio"] { padding:11px 14px; border-radius:14px; width:100%; margin:0; }
[data-testid="stSidebar"] label[data-baseweb="radio"] > div:first-child { display:none !important; }
[data-testid="stSidebar"] label[data-baseweb="radio"] p { font-weight:700; color:__INK__ !important; }
[data-testid="stSidebar"] label[data-baseweb="radio"]:hover { background:#F1F2FE; }
[data-testid="stSidebar"] label[data-baseweb="radio"]:has(input:checked) {
  background:linear-gradient(100deg,__PRI__,#7C5CFF); box-shadow:0 8px 18px rgba(79,70,229,.30); }
[data-testid="stSidebar"] label[data-baseweb="radio"]:has(input:checked) p { color:#fff !important; }

/* Inputs */
[data-testid="stWidgetLabel"] p { color:__INK__ !important; font-weight:600; font-size:.85rem; }
[data-testid="stSidebar"] [data-baseweb="input"], [data-testid="stSidebar"] [data-baseweb="base-input"],
[data-testid="stSidebar"] [data-baseweb="select"] > div, [data-testid="stSidebar"] [data-testid="stNumberInputContainer"] {
  background:#F3F4FC !important; border:1px solid __LINE__ !important; border-radius:12px !important; }
[data-testid="stSidebar"] input { background:transparent !important; color:__INK__ !important; -webkit-text-fill-color:__INK__ !important; }
[data-testid="stSidebar"] [data-baseweb="select"] * { color:__INK__ !important; }
[data-testid="stSidebar"] [data-baseweb="select"] svg, [data-testid="stSidebar"] [data-testid="stNumberInputContainer"] button * {
  fill:__INK__ !important; color:__INK__ !important; }
[data-testid="stSidebar"] [data-testid="stNumberInputContainer"] button { background:transparent !important; }
[data-testid="stSidebar"] [data-testid="stSliderThumbValue"] { color:__PRI__ !important; font-weight:700; }
[data-testid="stSidebar"] [data-testid="stSliderTickBarMin"], [data-testid="stSidebar"] [data-testid="stSliderTickBarMax"] { color:__MUTED__ !important; }
[data-testid="stSidebar"] [role="slider"] { background:__PRI__ !important; }
[data-baseweb="popover"], [data-baseweb="popover"] ul { background:#fff !important; }
[data-baseweb="popover"] :is(li,span,div,p) { color:__INK__ !important; }

/* Buttons */
button[data-testid="stBaseButton-primary"], button[kind="primary"] { background:linear-gradient(100deg,__PRI__,#7C5CFF) !important;
  border:0 !important; border-radius:14px !important; min-height:46px; box-shadow:0 10px 22px rgba(79,70,229,.30); }
button[data-testid="stBaseButton-primary"] *, button[kind="primary"] * { color:#fff !important; font-weight:700; }
button[data-testid="stBaseButton-secondary"], button[kind="secondary"] { background:#fff !important;
  border:1px solid __LINE__ !important; border-radius:14px !important; min-height:44px; }
button[data-testid="stBaseButton-secondary"] *, button[kind="secondary"] * { color:__INK__ !important; font-weight:700; }

/* Header */
.top { display:flex; justify-content:space-between; align-items:flex-end; gap:16px; flex-wrap:wrap; margin-bottom:18px; }
.top .t { font-size:1.9rem; font-weight:800; letter-spacing:-.02em; line-height:1.1; }
.top .s { color:__MUTED__; font-size:.95rem; margin-top:6px; }
.chips { display:flex; gap:8px; flex-wrap:wrap; }
.chip { background:#fff; border-radius:999px; padding:8px 14px; font-size:.8rem; font-weight:600; box-shadow:0 4px 14px rgba(79,70,229,.08); }
.chip b { color:__PRI__; }

/* Cards */
.card { background:#fff; border-radius:24px; padding:22px 24px; box-shadow:0 10px 30px rgba(79,70,229,.07); }
.card .ct { font-weight:800; font-size:1.02rem; } .card .cs { color:__MUTED__; font-size:.82rem; margin:2px 0 14px; }

.hero { border-radius:28px; padding:28px 30px; color:#fff; position:relative; overflow:hidden; box-shadow:0 18px 40px rgba(0,0,0,.14); }
.hero:after { content:""; position:absolute; right:-70px; top:-90px; width:260px; height:260px; border-radius:50%; background:rgba(255,255,255,.10); }
.hero-main { display:flex; gap:28px; align-items:center; flex-wrap:wrap; position:relative; z-index:1; }
.badge-g { display:inline-block; background:rgba(255,255,255,.24); padding:6px 14px; border-radius:999px; font-weight:700; font-size:.82rem; }
.hero .adv { font-size:1.55rem; font-weight:800; line-height:1.22; margin-top:12px; max-width:360px; }
.meter { position:relative; height:10px; border-radius:999px; background:rgba(255,255,255,.28); margin-top:34px; }
.meter .fill { height:100%; border-radius:999px; background:#fff; }
.meter .tick { position:absolute; top:-7px; width:2px; height:24px; background:#fff; }
.meter .tick span { position:absolute; top:-19px; left:50%; transform:translateX(-50%); font-size:.7rem; white-space:nowrap; font-weight:700; }
.meter-l { display:flex; justify-content:space-between; font-size:.72rem; opacity:.9; margin-top:9px; }
.stats { display:flex; gap:12px; margin-top:18px; flex-wrap:wrap; position:relative; z-index:1; }
.stat { background:rgba(255,255,255,.18); border-radius:16px; padding:10px 15px; min-width:118px; }
.stat .k { font-size:.72rem; opacity:.9; } .stat .v { font-weight:800; font-size:1.1rem; }

.kv { display:flex; justify-content:space-between; align-items:center; padding:12px 0; border-bottom:1px solid #F0F1FA; font-size:.9rem; }
.kv:last-child { border-bottom:0; } .kv .k { color:__MUTED__; } .kv .v { font-weight:700; }
.tier { font-size:.72rem; font-weight:800; padding:3px 9px; border-radius:999px; margin-left:8px; color:#fff !important; }
.driver { display:flex; gap:12px; padding:13px 15px; border-radius:15px; background:#F6F7FE; margin-bottom:8px; font-size:.9rem; line-height:1.4; }
.driver i { width:10px; height:10px; border-radius:50%; margin-top:5px; flex:none; }

.brow { display:grid; grid-template-columns:96px 1fr 52px; gap:12px; align-items:center; margin:12px 0; font-size:.88rem; }
.brow .bl { font-weight:600; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
.wrow { display:grid; grid-template-columns:140px 1fr 52px 56px; gap:12px; align-items:center; margin:12px 0; font-size:.88rem; }
.wrow .bl { font-weight:600; }
.btrack { height:12px; border-radius:999px; background:#EEF0FB; overflow:hidden; }
.bfill { height:100%; border-radius:999px; }
.bval { font-weight:800; text-align:right; }
.dchip { font-weight:800; font-size:.74rem; padding:4px 8px; border-radius:999px; text-align:center; }
.dchip.dn { background:#DCFCE7; color:#15803D !important; } .dchip.up { background:#FEE2E2; color:#B91C1C !important; }
.dchip.base { background:#EEF0FB; color:__MUTED__ !important; }
.legend { display:flex; gap:18px; flex-wrap:wrap; font-size:.76rem; color:__MUTED__; margin-top:8px; }
.legend i { display:inline-block; width:10px; height:10px; border-radius:3px; margin-right:6px; }

.kpi { background:#fff; border-radius:24px; padding:20px 22px; box-shadow:0 10px 30px rgba(79,70,229,.07); position:relative; overflow:hidden; }
.kpi .l { color:__MUTED__; font-size:.82rem; font-weight:600; }
.kpi .v { font-size:2.05rem; font-weight:800; line-height:1.15; margin-top:6px; letter-spacing:-.02em; }
.kpi .n { color:__MUTED__; font-size:.78rem; margin-top:3px; }
.kpi.red { background:linear-gradient(135deg,#EF4444,#FF7A59); box-shadow:0 16px 34px rgba(239,68,68,.30); }
.kpi.red * { color:#fff !important; } .kpi.red .l, .kpi.red .n { opacity:.9; }
.kpi svg { position:absolute; right:18px; top:20px; }

.heat { display:grid; gap:6px; }
.hh { color:__MUTED__; font-size:.74rem; font-weight:700; text-align:center; align-self:end; }
.hr { color:__MUTED__; font-size:.76rem; font-weight:700; display:flex; align-items:center; }
.hc { border-radius:11px; padding:12px 2px; text-align:center; font-weight:800; font-size:.82rem; }

.tbl { width:100%; border-collapse:collapse; font-size:.88rem; }
.tbl th { text-align:left; color:__MUTED__; font-weight:600; padding:10px 12px; border-bottom:1px solid __LINE__; font-size:.78rem; }
.tbl td { padding:12px; border-bottom:1px solid #F0F1FA; }
.rpill { color:#fff !important; font-weight:800; font-size:.72rem; padding:4px 10px; border-radius:999px; }
.empty { text-align:center; padding:34px 10px; color:__MUTED__; font-size:.92rem; }
.note { color:__MUTED__; font-size:.78rem; margin-top:14px; line-height:1.5; }

/* ---- Typography and spacing pass ---- */
html, body, .stApp { -webkit-font-smoothing:antialiased; text-rendering:optimizeLegibility; }
.ui { font-size:15px; line-height:1.5; }
.ui, .ui * { font-family:'Plus Jakarta Sans','Inter','Segoe UI',system-ui,-apple-system,sans-serif !important; }
.ui svg text { font-family:inherit !important; }
[data-testid="stMain"] [data-testid="stVerticalBlock"] { gap:1.25rem; }
[data-testid="stMain"] [data-testid="stHorizontalBlock"] { gap:1.5rem; }
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap:1.1rem; }

.top .t { font-size:2.1rem; } .top .s { font-size:1rem; margin-top:8px; }
.chip { font-size:.86rem; padding:9px 16px; border:1px solid __LINE__; }
.card { padding:26px 28px; border:1px solid __LINE__; box-shadow:0 12px 32px rgba(40,50,120,.08); }
.card .ct { font-size:1.12rem; font-weight:800; letter-spacing:-.01em; }
.card .cs { font-size:.9rem; margin:4px 0 20px; }
.kpi { padding:24px 26px; border:1px solid __LINE__; }
.kpi .l { font-size:.9rem; font-weight:700; } .kpi .v { font-size:2.2rem; } .kpi .n { font-size:.84rem; margin-top:6px; }

.hero .adv { font-size:1.7rem; } .badge-g { font-size:.88rem; padding:7px 16px; }
.stat { padding:12px 18px; } .stat .k { font-size:.8rem; } .stat .v { font-size:1.2rem; }
.meter-l, .meter .tick span { font-size:.8rem; }

.kv { padding:15px 0; font-size:.98rem; } .kv .k { font-weight:600; }
.driver { padding:15px 18px; gap:14px; font-size:.96rem; line-height:1.5; margin-bottom:10px; }
.brow { grid-template-columns:112px 1fr 60px; margin:16px 0; font-size:.95rem; gap:14px; }
.wrow { grid-template-columns:150px 1fr 60px 64px; margin:16px 0; font-size:.95rem; gap:14px; }
.btrack { height:14px; } .bval { font-size:.98rem; }
.legend { font-size:.84rem; margin-top:14px; gap:22px; }
.hh { font-size:.82rem; } .hr { font-size:.84rem; } .hc { font-size:.9rem; padding:14px 2px; }
.tbl { font-size:.95rem; } .tbl th { font-size:.84rem; padding:12px 14px; } .tbl td { padding:14px; }
.tier { font-size:.78rem; } .dchip { font-size:.8rem; } .rpill { font-size:.78rem; }
.note { font-size:.84rem; line-height:1.6; } .empty { font-size:1rem; }

.brand b { font-size:1.15rem; } .brand span { font-size:.82rem; }
.side-label { font-size:.82rem; margin:22px 0 8px; }
.model-card .k { font-size:.8rem; } .model-card .v { font-size:1.05rem; }
[data-testid="stWidgetLabel"] p { font-size:.92rem !important; font-weight:700 !important; }
[data-testid="stSidebar"] label[data-baseweb="radio"] p { font-size:1rem; }
[data-testid="stSidebar"] [data-testid="stSliderTickBarMin"], [data-testid="stSidebar"] [data-testid="stSliderTickBarMax"] { font-size:.8rem; }

@media (max-width:760px) { .block-container { padding:1rem !important; } .top .t { font-size:1.5rem; }
  .brow, .wrow { grid-template-columns:80px 1fr 48px; } .wrow .dchip { display:none; } }
@media (prefers-reduced-motion: reduce) { * { transition:none !important; animation:none !important; } }
</style>
"""
for k, v in {"__INK__": INK, "__MUTED__": MUTED, "__BG__": BG, "__LINE__": LINE, "__PRI__": PRI, "__PRI2__": PRI2}.items():
    CSS = CSS.replace(k, v)
st.markdown(CSS, unsafe_allow_html=True)

# Slider fill falls back to indigo when .streamlit/config.toml is missing.
if str(st.get_option("theme.primaryColor") or "").lower() != PRI.lower():
    st.markdown("<style>[data-testid='stSlider'] [data-baseweb='slider'] {filter:hue-rotate(243deg);}</style>",
                unsafe_allow_html=True)

# ---------- Sidebar ----------
with st.sidebar:
    md('<div class="ui brand"><div class="logo">💳</div><div><b>BNPL Risk</b><span>Default risk desk</span></div></div>')
    page = st.radio("Navigate", list(NAV), format_func=NAV.get, key="nav", label_visibility="collapsed")
    save = False
    if page == "Assess":
        md('<div class="ui side-label">Customer profile</div>')
        st.selectbox("Load an example", list(PRESETS), key="preset", on_change=apply_preset)
        credit_score = st.slider("Credit score", 300, 850, key="credit_input")
        annual_income = st.number_input("Annual income (₹)", 10000, 500000, step=1000, key="income_input")
        checkout_time = st.slider("Checkout time (seconds)", 1, 180, key="checkout_input")
        provider = st.selectbox("BNPL provider", providers, key="provider_input")
        connection = st.selectbox("Connection type", connections, key="connection_input")
        ss["_profile"] = {"credit": credit_score, "income": annual_income, "checkout": checkout_time,
                          "provider": provider, "connection": connection}
        st.write("")
        save = st.button("Save to history", type="primary", use_container_width=True)
    md(f'<div class="ui model-card"><div class="k">Model</div><div class="v">{esc(model_name)}</div>'
       f'<div class="k">Decision cut-off</div><div class="v" style="margin:0">{cutoff * 100:.1f}%</div></div>')

# ============================================================
# PAGE: ASSESS
# ============================================================
if page == "Assess":
    top("Customer risk assessment", "Change the profile in the sidebar. The result updates instantly.")
    p = ss["_profile"]
    try:
        score = predict_risk(p["credit"], p["income"], p["checkout"], p["provider"], p["connection"])
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")
        st.stop()

    percent = round(100 * score, 1)
    label, key, colour, advice = band(score)

    if save:
        ss["history"].append({"Credit score": p["credit"], "Income": p["income"], "Checkout (s)": p["checkout"],
                              "Provider": p["provider"], "Connection": p["connection"],
                              "Chance of default %": percent, "Result": label.upper()})
        st.toast("Saved to history", icon="✅")

    # Hero
    topv = max(cutoff * 2, score * 1.15, 0.1)
    pos = lambda v: min(max(v / topv, 0), 1) * 100
    diff = (score - cutoff) * 100
    g1, g2 = GRAD[key]
    hero = f'''
    <div class="ui hero" style="background:linear-gradient(135deg,{g1},{g2})">
    <div class="hero-main">{ring(score, f"{percent}%", "chance of default")}
    <div><span class="badge-g">{label}</span><div class="adv">{esc(advice)}</div></div></div>
    <div class="meter"><div class="fill" style="width:{pos(score):.1f}%"></div>
    <div class="tick" style="left:{pos(cutoff):.1f}%"><span>Cut-off</span></div></div>
    <div class="meter-l"><span>0%</span><span>{topv * 100:.0f}%</span></div>
    <div class="stats">
    <div class="stat"><div class="k">Default probability</div><div class="v">{percent}%</div></div>
    <div class="stat"><div class="k">Decision cut-off</div><div class="v">{cutoff * 100:.1f}%</div></div>
    <div class="stat"><div class="k">Versus cut-off</div><div class="v">{abs(diff):.1f} pts {"above" if diff >= 0 else "below"}</div></div>
    </div></div>'''

    tier, tcol = credit_tier(p["credit"])
    snap = f'''
    <div class="kv"><span class="k">Credit score</span><span class="v">{p["credit"]}<span class="tier" style="background:{tcol}">{tier}</span></span></div>
    <div class="kv"><span class="k">Annual income</span><span class="v">₹{p["income"]:,}</span></div>
    <div class="kv"><span class="k">Checkout time</span><span class="v">{p["checkout"]} seconds</span></div>
    <div class="kv"><span class="k">BNPL provider</span><span class="v">{esc(p["provider"])}</span></div>
    <div class="kv"><span class="k">Connection</span><span class="v">{esc(p["connection"])}</span></div>'''

    c1, c2 = st.columns([3, 2], gap="large")
    with c1:
        md(hero)
    with c2:
        md(card(snap, "Customer snapshot", "The profile being scored"))

    # Drivers
    f = []
    if p["credit"] < 580:
        f.append((RISK, "Credit score is below 580, the strongest risk signal in the data."))
    else:
        f.append((SAFE, "Credit score is 580 or higher, where the sample shows fewer defaults."))
    if p["connection"] == "VPN" and p["credit"] < 580:
        f.append((RISK, "VPN combined with a low credit score is a higher-risk pairing."))
    elif p["connection"] == "VPN":
        f.append((WATCH, "VPN users default more often in the sample data."))
    else:
        f.append((SAFE, "No VPN connection."))
    if p["checkout"] <= 15:
        f.append((WATCH, "Checkout took 15 seconds or less, which is slightly riskier."))
    if p["provider"] == "Afterpay":
        f.append((WATCH, "Afterpay has a slightly higher default rate in the sample."))
    drivers = "".join(f'<div class="driver"><i style="background:{c}"></i><div>{esc(t)}</div></div>' for c, t in f)
    drivers += '<div class="note">Patterns in the inputs, not SHAP values or proof of cause.</div>'

    # What-if
    wi = []
    if p["credit"] < 580:
        wi.append(("Credit score 600", predict_risk(600, p["income"], p["checkout"], p["provider"], p["connection"])))
    if p["connection"] == "VPN" and "WiFi" in connections:
        wi.append(("No VPN (WiFi)", predict_risk(p["credit"], p["income"], p["checkout"], p["provider"], "WiFi")))
    if p["checkout"] <= 15:
        wi.append(("60-second checkout", predict_risk(p["credit"], p["income"], 60, p["provider"], p["connection"])))
    if p["provider"] == "Afterpay" and "Affirm" in providers:
        wi.append(("Provider is Affirm", predict_risk(p["credit"], p["income"], p["checkout"], "Affirm", p["connection"])))
    if not wi:
        wi_html = '<div class="empty">No what-if scenarios apply to this profile.</div>'
    else:
        rows = [("Current", percent, "base", INK)] + [
            (n, round(100 * s, 1), "dn" if 100 * s < percent else "up", SAFE if 100 * s < percent else RISK) for n, s in wi]
        mx = max(r[1] for r in rows) * 1.15 or 1
        wi_html = ""
        for n, v, cls, col in rows:
            chip = "now" if cls == "base" else f"{v - percent:+.1f}"
            wi_html += (f'<div class="wrow"><div class="bl">{esc(n)}</div><div class="btrack"><div class="bfill" '
                        f'style="width:{v / mx * 100:.1f}%;background:{col}"></div></div><div class="bval">{v:.1f}%</div>'
                        f'<span class="dchip {cls}">{chip}</span></div>')

    d1, d2 = st.columns(2, gap="large")
    with d1:
        md(card(drivers, "What drives this result", "Signals found in the inputs"))
    with d2:
        md(card(wi_html, "What if?", "One change at a time, compared with the current result"))

# ============================================================
# PAGE: PORTFOLIO
# ============================================================
elif page == "Portfolio":
    top("Portfolio insights", "How defaults are spread across customers in the cleaned dataset.")


    @st.cache_data
    def load_dataset(path, mtime):
        return pd.read_csv(path)

    path = "bnpl_dataset_cleaned.csv"
    if not os.path.exists(path):
        md(card('<div class="empty">Place <b>bnpl_dataset_cleaned.csv</b> beside <b>app.py</b> to see these charts.</div>'))
    else:
        try:
            data = load_dataset(path, os.path.getmtime(path))
            missing = {"default_flag", "credit_score", "connection_type", "bnpl_provider"}.difference(data.columns)
            if missing:
                md(card('<div class="empty">Dataset is missing columns: ' + esc(", ".join(sorted(missing))) + "</div>"))
            elif data.empty:
                md(card('<div class="empty">The cleaned dataset is empty.</div>'))
            else:
                overall = float(data["default_flag"].mean() * 100)
                n_def = int((data["default_flag"] == 1).sum())
                low_credit = int((data["credit_score"] < 580).sum())
                trend = data.groupby(pd.cut(data["credit_score"], 6), observed=True)["default_flag"].mean().values
                lo, hi = float(trend.min()), float(trend.max())
                pts = " ".join(f"{i * 100 / max(len(trend) - 1, 1):.0f},{34 - 30 * (v - lo) / ((hi - lo) or 1):.0f}"
                               for i, v in enumerate(trend))
                spark = ('<svg width="100" height="38" viewBox="0 0 100 38"><polyline points="' + pts +
                         '" fill="none" stroke="#fff" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/></svg>')
                kpis = [
                    ("Purchases", f"{len(data):,}", "All recorded transactions", "", ""),
                    ("Default rate", f"{overall:.1f}%", f"{n_def:,} defaulted purchases", "red", spark),
                    ("Average credit score", f"{data['credit_score'].mean():.0f}", "Across all customers", "", ""),
                    ("Credit score below 580", f"{low_credit:,}", f"{100 * low_credit / len(data):.1f}% of purchases", "", ""),
                ]
                for col, (l, v, n, cls, extra) in zip(st.columns(4, gap="medium"), kpis):
                    with col:
                        md(f'<div class="ui kpi {cls}">{extra}<div class="l">{l}</div><div class="v">{v}</div><div class="n">{n}</div></div>')

                bands = ["300–399", "400–499", "500–579", "580–649", "650–749", "750–850"]
                data = data.assign(score_band=pd.cut(data["credit_score"], [299, 399, 499, 579, 649, 749, 850],
                                                     labels=bands, include_lowest=True))
                band_df = grouped_rate(data, "score_band").set_index("score_band").reindex(bands).dropna().reset_index()

                a1, a2 = st.columns([3, 2], gap="large")
                with a1:
                    md(card(col_chart(band_df["score_band"].tolist(), band_df["rate"].tolist(), overall) + legend(overall),
                            "Default rate by credit score", "Lower scores default far more often"))
                with a2:
                    md(card(bar_rows(grouped_rate(data, "connection_type"), "connection_type", overall) + legend(overall),
                            "By connection type", "VPN and mobile compared with WiFi"))

                b1, b2 = st.columns([2, 3], gap="large")
                with b1:
                    md(card(bar_rows(grouped_rate(data, "bnpl_provider"), "bnpl_provider", overall) + legend(overall),
                            "By BNPL provider", "Provider-level default rate"))
                with b2:
                    hm = (data.groupby(["score_band", "connection_type"], observed=True)["default_flag"].mean() * 100).unstack()
                    hm = hm.reindex(bands).dropna(how="all")
                    mxv = float(np.nanmax(hm.values)) or 1
                    grid = f'<div class="heat" style="grid-template-columns:78px repeat({len(hm.columns)},1fr)"><div></div>'
                    grid += "".join(f'<div class="hh">{esc(c)}</div>' for c in hm.columns)
                    for b, row in hm.iterrows():
                        grid += f'<div class="hr">{esc(b)}</div>'
                        for v in row.values:
                            if pd.isna(v):
                                grid += '<div class="hc" style="background:#F3F4FA;color:#B6BBD0">–</div>'
                            else:
                                t = v / mxv
                                grid += (f'<div class="hc" style="background:{mix("#EEF0FD", "#EF4444", t)};'
                                         f'color:{"#fff" if t > .55 else INK}">{v:.1f}%</div>')
                    md(card(grid + "</div>", "Credit score and connection together", "Default rate for each combination"))

                if "checkout_time_seconds" in data.columns:
                    tb = ["1–15 s", "16–30 s", "31–60 s", "61–120 s", "121+ s"]
                    data["speed"] = pd.cut(data["checkout_time_seconds"], [-np.inf, 15, 30, 60, 120, np.inf], labels=tb)
                    sp = grouped_rate(data, "speed").set_index("speed").reindex(tb).dropna().reset_index()
                    md(card(bar_rows(sp, "speed", overall, order=sp["speed"].tolist()) + legend(overall),
                            "Default rate by checkout speed", "Faster checkouts compared with slower ones"))

                md('<div class="ui note">These are descriptive patterns in sample data. They do not prove cause or '
                   'guarantee how future customers will behave.</div>')
        except Exception as exc:
            st.error(f"Could not read or chart the cleaned dataset: {exc}")

# ============================================================
# PAGE: HISTORY
# ============================================================
else:
    top("Assessment history", "Customers you saved during this session.")
    hist = ss["history"]
    if not hist:
        md(card('<div class="empty">Nothing saved yet.<br>Open <b>Assess customer</b>, set a profile and select <b>Save to history</b>.</div>'))
    else:
        table = pd.DataFrame(hist)
        n_high = int((table["Result"] == "HIGH RISK").sum())
        ks = [("Saved checks", f"{len(table)}", "This session", ""),
              ("High-risk results", f"{n_high}", "Above the cut-off", "red"),
              ("Average chance of default", f'{table["Chance of default %"].mean():.1f}%', "Across saved checks", "")]
        for col, (l, v, n, cls) in zip(st.columns(3, gap="medium"), ks):
            with col:
                md(f'<div class="ui kpi {cls}"><div class="l">{l}</div><div class="v">{v}</div><div class="n">{n}</div></div>')

        colors = {"LOW RISK": SAFE, "MEDIUM RISK": WATCH, "HIGH RISK": RISK}
        head = "".join(f"<th>{esc(c)}</th>" for c in table.columns)
        body = ""
        for _, r in table.iloc[::-1].iterrows():
            tds = ""
            for c in table.columns:
                if c == "Result":
                    tds += f'<td><span class="rpill" style="background:{colors[r[c]]}">{esc(r[c].title())}</span></td>'
                elif c == "Income":
                    tds += f"<td>₹{int(r[c]):,}</td>"
                elif c == "Chance of default %":
                    tds += f"<td><b>{r[c]}%</b></td>"
                else:
                    tds += f"<td>{esc(r[c])}</td>"
            body += f"<tr>{tds}</tr>"
        h1, h2 = st.columns([3, 2], gap="large")
        with h1:
            md(card(f'<div style="overflow-x:auto"><table class="tbl"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>',
                    "Saved assessments", "Newest first"))
        with h2:
            counts = table["Result"].value_counts()
            mx = max(counts.max(), 1) * 1.15
            dist = ""
            for lab in ["LOW RISK", "MEDIUM RISK", "HIGH RISK"]:
                n = int(counts.get(lab, 0))
                dist += (f'<div class="brow"><div class="bl">{lab.title()}</div><div class="btrack"><div class="bfill" '
                         f'style="width:{n / mx * 100:.1f}%;background:{colors[lab]}"></div></div><div class="bval">{n}</div></div>')
            md(card(dist, "Result mix", "How many checks fell in each band"))
        st.write("")
        b1, b2 = st.columns(2)
        b1.download_button("Download history (CSV)", table.to_csv(index=False).encode("utf-8"),
                           "bnpl_checks.csv", "text/csv", use_container_width=True)
        if b2.button("Clear history", use_container_width=True):
            ss["history"] = []
            st.rerun()

md('<div class="ui note" style="text-align:center;margin-top:26px">BNPL Risk Desk · Prototype on sample data. '
   'Decision support only, human review required.</div>')
