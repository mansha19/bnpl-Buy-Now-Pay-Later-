import os
import html
import joblib
import numpy as np
import pandas as pd
import altair as alt
import streamlit as st

# ============================================================
# BNPL Default Risk Dashboard
# Same model, scaler and feature engineering as the notebook.
# Only the interface, layout and charts have been redesigned.
# ============================================================

st.set_page_config(
    page_title="BNPL Risk Desk",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------- Design tokens ----------
INK, MUTED, PAPER, CARD = "#14221F", "#5E6D69", "#F2F5F3", "#FFFFFF"
TEAL, SAFE, WATCH, RISK = "#0F5C5A", "#1F8A5B", "#D18A06", "#C5372F"
LINE = "#DDE5E1"

# ---------- Load saved model ----------
@st.cache_resource
def load_model_artifacts():
    return joblib.load("bnpl_model.joblib")

try:
    saved = load_model_artifacts()
    model = saved["model"]
    scaler = saved["scaler"]
    columns = saved["columns"]
    cont_cols = saved["cont_cols"]
    cutoff = float(saved["cutoff"])
    model_name = str(saved["model_name"])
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


# ---------- Prediction (unchanged feature preparation) ----------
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
    """Returns (label, css class, colour, advice)."""
    if score >= cutoff:
        return "High risk", "high", RISK, "Send for manual review before approving."
    if score >= cutoff / 2:
        return "Medium risk", "mid", WATCH, "Below the cut-off. Approve with a closer look."
    return "Low risk", "low", SAFE, "Standard approval path."


def esc(v):
    return html.escape(str(v))


# ---------- Presets ----------
PRESETS = {
    "Custom customer": {"credit": 650, "income": 60000, "checkout": 60,
                        "provider": providers[0], "connection": connections[0]},
    "Safe example": {"credit": 720, "income": 85000, "checkout": 75,
                     "provider": "Affirm", "connection": "WiFi"},
    "Risky example": {"credit": 520, "income": 32000, "checkout": 10,
                      "provider": "Afterpay", "connection": "VPN"},
}


def apply_preset():
    p = PRESETS[st.session_state["preset"]]
    st.session_state["credit_input"] = p["credit"]
    st.session_state["income_input"] = p["income"]
    st.session_state["checkout_input"] = p["checkout"]
    st.session_state["provider_input"] = p["provider"] if p["provider"] in providers else providers[0]
    st.session_state["connection_input"] = p["connection"] if p["connection"] in connections else connections[0]


if "credit_input" not in st.session_state:
    st.session_state["preset"] = "Custom customer"
    apply_preset()
st.session_state.setdefault("history", [])
st.session_state.setdefault("last", None)

# ---------- Styling ----------
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,600;12..96,700;12..96,800&family=Figtree:wght@400;500;600;700&display=swap');

html, body, [class*="css"], .stApp {{ font-family: 'Figtree', sans-serif; color: {INK}; }}
.stApp {{ background: {PAPER}; }}
.block-container {{ max-width: 1360px; padding-top: 1.2rem; padding-bottom: 3rem; }}
#MainMenu, footer {{ visibility: hidden; }}
[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stSidebar"] {{ background: {CARD}; border-right: 1px solid {LINE}; }}

h1, h2, h3, .display {{ font-family: 'Bricolage Grotesque', sans-serif !important; letter-spacing: -.01em; }}

/* Top bar */
.topbar {{ display:flex; align-items:center; justify-content:space-between; gap:16px;
  flex-wrap:wrap; padding:6px 0 18px; }}
.topbar h1 {{ font-size: 1.9rem; font-weight:800; margin:0; color:{INK}; }}
.topbar .sub {{ color:{MUTED}; font-size:.95rem; margin-top:2px; }}
.chips {{ display:flex; gap:8px; flex-wrap:wrap; }}
.chip {{ border:1px solid {LINE}; background:{CARD}; border-radius:999px; padding:6px 13px;
  font-size:.82rem; font-weight:600; color:{INK}; }}
.chip b {{ color:{TEAL}; }}

/* Section headings */
.h2 {{ font-family:'Bricolage Grotesque',sans-serif; font-size:1.2rem; font-weight:700; margin:4px 0 2px; }}
.cap {{ color:{MUTED}; font-size:.88rem; margin-bottom:12px; }}

/* Containers */
div[data-testid="stVerticalBlockBorderWrapper"] {{
  background:{CARD}; border:1px solid {LINE} !important; border-radius:14px !important; box-shadow:none; }}
div[data-testid="stMetric"] {{ background:{CARD}; border:1px solid {LINE}; border-radius:12px; padding:14px 16px; }}
div[data-testid="stMetricLabel"] {{ color:{MUTED}; }}
div[data-testid="stMetricValue"] {{ font-family:'Bricolage Grotesque',sans-serif; font-weight:800; }}

/* KPI strip */
.kpi {{ background:{CARD}; border:1px solid {LINE}; border-radius:14px; padding:16px 18px; height:100%; }}
.kpi .l {{ color:{MUTED}; font-size:.82rem; font-weight:600; }}
.kpi .v {{ font-family:'Bricolage Grotesque',sans-serif; font-size:2rem; font-weight:800; line-height:1.15; margin-top:4px; }}
.kpi .n {{ color:{MUTED}; font-size:.78rem; margin-top:2px; }}

/* Verdict card */
.verdict {{ border-radius:16px; padding:24px 26px; border:1px solid; }}
.verdict.low  {{ background:#EAF6F0; border-color:#B7DEC9; }}
.verdict.mid  {{ background:#FDF4E0; border-color:#EBD08F; }}
.verdict.high {{ background:#FBEAE8; border-color:#EDB5B0; }}
.verdict .state {{ font-weight:700; font-size:.95rem; display:flex; align-items:center; gap:8px; }}
.dot {{ width:10px; height:10px; border-radius:50%; display:inline-block; }}
.verdict .pct {{ font-family:'Bricolage Grotesque',sans-serif; font-size:4.2rem; font-weight:800; line-height:1; margin:10px 0 4px; }}
.verdict .pct small {{ font-size:1.4rem; font-weight:700; color:{MUTED}; }}
.verdict .adv {{ font-size:1.02rem; font-weight:500; }}
.verdict .meta {{ color:{MUTED}; font-size:.82rem; margin-top:12px; }}

/* Factors */
.factor {{ display:flex; gap:11px; align-items:flex-start; padding:11px 14px; border-radius:11px;
  border:1px solid {LINE}; background:{CARD}; margin-bottom:8px; font-size:.92rem; }}
.factor i {{ width:8px; height:8px; border-radius:50%; margin-top:7px; flex:none; }}

/* Buttons & tabs */
.stButton > button[kind="primary"] {{ background:{TEAL}; border:0; color:#fff; border-radius:10px;
  min-height:46px; font-weight:700; }}
.stButton > button[kind="primary"]:hover {{ background:#0B4846; }}
.stButton > button {{ border-radius:10px; }}
.stTabs [data-baseweb="tab-list"] {{ gap:6px; border-bottom:1px solid {LINE}; }}
.stTabs [data-baseweb="tab"] {{ font-weight:700; padding:10px 16px; }}
.stTabs [aria-selected="true"] {{ color:{TEAL}; }}
.foot {{ text-align:center; color:#8A9893; font-size:.8rem; margin-top:34px; }}

@media (prefers-reduced-motion: reduce) {{ * {{ animation:none !important; transition:none !important; }} }}
@media (max-width:700px) {{ .verdict .pct {{ font-size:3.2rem; }} .topbar h1 {{ font-size:1.5rem; }} }}
</style>
""", unsafe_allow_html=True)

# ---------- Altair theme ----------
def style(chart, height=240):
    return (chart.properties(height=height)
            .configure_view(stroke=None)
            .configure_axis(labelColor=MUTED, titleColor=MUTED, gridColor="#E8EEEB",
                            domainColor=LINE, tickColor=LINE, labelFont="Figtree", titleFont="Figtree",
                            labelFontSize=12, titleFontSize=12)
            .configure_legend(labelColor=MUTED, titleColor=MUTED))


def rate_chart(df, field, order=None, overall=None, height=240):
    """Horizontal bars: red when above the portfolio average, teal when at or below."""
    d = df.copy()
    base = alt.Chart(d).encode(
        y=alt.Y(f"{field}:N", sort=order if order else "-x", title=None),
        x=alt.X("rate:Q", title="Default rate (%)", scale=alt.Scale(domainMin=0)),
        tooltip=[alt.Tooltip(f"{field}:N", title="Group"),
                 alt.Tooltip("rate:Q", title="Default rate %", format=".1f"),
                 alt.Tooltip("n:Q", title="Purchases", format=",")],
    )
    bars = base.mark_bar(cornerRadiusEnd=4, size=20).encode(
        color=alt.condition(f"datum.rate > {overall}", alt.value(RISK), alt.value(TEAL)))
    text = base.mark_text(align="left", dx=5, color=INK, fontWeight="bold", fontSize=12).encode(
        text=alt.Text("rate:Q", format=".1f"))
    layers = bars + text
    if overall is not None:
        rule = alt.Chart(pd.DataFrame({"x": [overall]})).mark_rule(
            color=INK, strokeDash=[4, 4], opacity=.55).encode(x="x:Q")
        layers = layers + rule
    return style(layers, height)


def grouped_rate(data, key):
    g = data.groupby(key, observed=True, dropna=False)["default_flag"].agg(["mean", "size"]).reset_index()
    g.columns = [key, "rate", "n"]
    g["rate"] = g["rate"] * 100
    g[key] = g[key].astype(str)
    return g


# ---------- Sidebar ----------
with st.sidebar:
    st.markdown("### 💳 BNPL Risk Desk")
    st.caption("Default risk decision support")
    st.divider()
    st.radio("Start from", list(PRESETS), key="preset", on_change=apply_preset,
             help="Load a sample profile or enter your own customer details.")
    st.divider()
    st.markdown("**How scores are grouped**")
    st.markdown(
        f"🟢 **Low** · below {cutoff / 2:.3f}  \n"
        f"🟠 **Medium** · {cutoff / 2:.3f} to {cutoff:.3f}  \n"
        f"🔴 **High** · {cutoff:.3f} or more"
    )
    st.divider()
    st.caption(f"Model: {model_name}")
    st.caption(f"Decision cut-off: {cutoff}")
    st.warning("Prototype trained on sample data. Use it to support a decision, not to make one.")

# ---------- Top bar ----------
st.markdown(
    '<div class="topbar"><div>'
    '<h1>BNPL Default Risk Dashboard</h1>'
    '<div class="sub">Score a customer, test what-if changes and see how the portfolio behaves.</div></div>'
    '<div class="chips">'
    f'<span class="chip">Model <b>{esc(model_name)}</b></span>'
    f'<span class="chip">Cut-off <b>{esc(cutoff)}</b></span>'
    '<span class="chip">Sample data</span></div></div>',
    unsafe_allow_html=True,
)

tab1, tab2, tab3 = st.tabs(["Assess customer", "Portfolio insights", "History"])

# ============================================================
# TAB 1: ASSESS CUSTOMER
# ============================================================
with tab1:
    form_col, result_col = st.columns([5, 6], gap="large")

    with form_col:
        st.markdown('<div class="h2">Customer details</div>', unsafe_allow_html=True)
        st.markdown('<div class="cap">Change any value, then run the assessment.</div>', unsafe_allow_html=True)
        with st.container(border=True):
            credit_score = st.slider("Credit score", 300, 850, key="credit_input")
            annual_income = st.number_input("Annual income (₹)", 10000, 500000, step=1000, key="income_input")
            checkout_time = st.slider("Checkout time (seconds)", 1, 180, key="checkout_input")
            a, b = st.columns(2)
            with a:
                provider = st.selectbox("BNPL provider", providers, key="provider_input")
            with b:
                connection = st.selectbox("Connection type", connections, key="connection_input")
            check = st.button("Assess risk", type="primary", use_container_width=True)
            st.caption("Uses the saved model and scaler. Nothing is retrained.")

    if check:
        try:
            score = predict_risk(credit_score, annual_income, checkout_time, provider, connection)
            st.session_state["last"] = {
                "score": score, "credit_score": credit_score, "annual_income": annual_income,
                "checkout_time": checkout_time, "provider": provider, "connection": connection,
            }
            st.session_state["history"].append({
                "Credit score": credit_score, "Income": annual_income, "Checkout (s)": checkout_time,
                "Provider": provider, "Connection": connection,
                "Chance of default %": round(100 * score, 1),
                "Result": band(score)[0].upper(),
            })
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")

    last = st.session_state["last"]

    with result_col:
        if last is None:
            st.markdown('<div class="h2">Result</div>', unsafe_allow_html=True)
            st.info("Set the customer details and select **Assess risk**. The result, the reasons and "
                    "what-if comparisons will appear here.")
        else:
            score = last["score"]
            percent = round(100 * score, 1)
            label, css, colour, advice = band(score)

            # Linear risk meter with the three bands and the cut-off.
            top = max(cutoff * 2, score * 1.12, 0.1)
            pos = lambda v: min(max(v / top, 0), 1) * 100
            p_low, p_cut, p_me = pos(cutoff / 2), pos(cutoff), pos(score)
            lab = lambda p: min(max(p, 6), 94)
            meter = (
                '<svg width="100%" height="78" role="img" aria-label="Risk meter">'
                f'<rect x="0" y="36" width="{p_low:.1f}%" height="12" rx="6" fill="{SAFE}" opacity=".85"/>'
                f'<rect x="{p_low:.1f}%" y="36" width="{p_cut - p_low:.1f}%" height="12" fill="{WATCH}" opacity=".85"/>'
                f'<rect x="{p_cut:.1f}%" y="36" width="{100 - p_cut:.1f}%" height="12" rx="6" fill="{RISK}" opacity=".85"/>'
                f'<line x1="{p_cut:.1f}%" x2="{p_cut:.1f}%" y1="30" y2="54" stroke="{INK}" stroke-width="2" stroke-dasharray="3 3"/>'
                f'<line x1="{p_me:.1f}%" x2="{p_me:.1f}%" y1="22" y2="62" stroke="{INK}" stroke-width="4" stroke-linecap="round"/>'
                f'<circle cx="{p_me:.1f}%" cy="42" r="7" fill="#fff" stroke="{INK}" stroke-width="3"/>'
                f'<text x="{lab(p_me):.1f}%" y="14" text-anchor="middle" font-size="12" font-weight="700" fill="{INK}">This customer</text>'
                f'<text x="{lab(p_cut):.1f}%" y="76" text-anchor="middle" font-size="11" fill="{MUTED}">Cut-off {cutoff}</text>'
                f'<text x="0" y="76" font-size="11" fill="{MUTED}">0%</text>'
                '</svg>'
            )
            st.markdown('<div class="h2">Result</div>', unsafe_allow_html=True)
            st.markdown(
                f'<div class="verdict {css}">'
                f'<div class="state"><span class="dot" style="background:{colour}"></span>{label}</div>'
                f'<div class="pct">{percent}<small>% chance of default</small></div>'
                f'<div class="adv">{esc(advice)}</div>'
                f'<div style="margin-top:14px">{meter}</div>'
                '</div>',
                unsafe_allow_html=True,
            )

    if last is not None:
        score = last["score"]
        percent = round(100 * score, 1)
        why_col, sim_col = st.columns([5, 6], gap="large")

        with why_col:
            st.markdown('<div class="h2">What drives this result</div>', unsafe_allow_html=True)
            factors = []
            if last["credit_score"] < 580:
                factors.append((RISK, "Credit score is below 580, the strongest risk signal in the data."))
            else:
                factors.append((SAFE, "Credit score is 580 or higher, where the sample shows fewer defaults."))
            if last["connection"] == "VPN" and last["credit_score"] < 580:
                factors.append((RISK, "VPN combined with a low credit score is a higher-risk pairing."))
            elif last["connection"] == "VPN":
                factors.append((WATCH, "VPN users default more often in the sample data."))
            else:
                factors.append((SAFE, "No VPN connection."))
            if last["checkout_time"] <= 15:
                factors.append((WATCH, "Checkout took 15 seconds or less, which is slightly riskier."))
            if last["provider"] == "Afterpay":
                factors.append((WATCH, "Afterpay has a slightly higher default rate in the sample."))
            for c, t in factors:
                st.markdown(f'<div class="factor"><i style="background:{c}"></i><div>{esc(t)}</div></div>',
                            unsafe_allow_html=True)
            st.caption("These notes describe patterns in the inputs. They are not SHAP values or proof of cause.")

        with sim_col:
            st.markdown('<div class="h2">What if?</div>', unsafe_allow_html=True)
            st.markdown('<div class="cap">One change at a time, compared with the current result.</div>',
                        unsafe_allow_html=True)
            what_if = []
            if last["credit_score"] < 580:
                what_if.append(("Credit score of 600", predict_risk(
                    600, last["annual_income"], last["checkout_time"], last["provider"], last["connection"])))
            if last["connection"] == "VPN" and "WiFi" in connections:
                what_if.append(("No VPN (WiFi)", predict_risk(
                    last["credit_score"], last["annual_income"], last["checkout_time"], last["provider"], "WiFi")))
            if last["checkout_time"] <= 15:
                what_if.append(("60-second checkout", predict_risk(
                    last["credit_score"], last["annual_income"], 60, last["provider"], last["connection"])))
            if last["provider"] == "Afterpay" and "Affirm" in providers:
                what_if.append(("Provider is Affirm", predict_risk(
                    last["credit_score"], last["annual_income"], last["checkout_time"], "Affirm", last["connection"])))

            if not what_if:
                st.success("No what-if scenarios apply to this profile.")
            else:
                wf = pd.DataFrame(
                    [{"Scenario": "Current", "pct": percent}] +
                    [{"Scenario": n, "pct": round(100 * s, 1)} for n, s in what_if])
                wf["delta"] = wf["pct"] - percent
                chart = alt.Chart(wf).mark_bar(cornerRadiusEnd=4, size=22).encode(
                    y=alt.Y("Scenario:N", sort=None, title=None),
                    x=alt.X("pct:Q", title="Chance of default (%)", scale=alt.Scale(domainMin=0)),
                    color=alt.condition("datum.Scenario == 'Current'", alt.value(INK),
                                        alt.condition("datum.delta < 0", alt.value(SAFE), alt.value(RISK))),
                    tooltip=[alt.Tooltip("Scenario:N"), alt.Tooltip("pct:Q", title="Default %", format=".1f"),
                             alt.Tooltip("delta:Q", title="Change (pts)", format="+.1f")],
                )
                labels = alt.Chart(wf).mark_text(align="left", dx=5, fontWeight="bold", color=INK).encode(
                    y=alt.Y("Scenario:N", sort=None), x="pct:Q", text=alt.Text("pct:Q", format=".1f"))
                with st.container(border=True):
                    st.altair_chart(style(chart + labels, 40 + 38 * len(wf)), use_container_width=True)

# ============================================================
# TAB 2: PORTFOLIO INSIGHTS
# ============================================================
@st.cache_data
def load_dataset(path, mtime):
    return pd.read_csv(path)

with tab2:
    st.markdown('<div class="h2">Portfolio insights</div>', unsafe_allow_html=True)
    st.markdown('<div class="cap">Observed defaults in the cleaned dataset. Red bars sit above the portfolio '
                'average, teal bars at or below it.</div>', unsafe_allow_html=True)

    path = "bnpl_dataset_cleaned.csv"
    if not os.path.exists(path):
        st.info("Place `bnpl_dataset_cleaned.csv` beside `app.py` to see these charts.")
    else:
        try:
            data = load_dataset(path, os.path.getmtime(path))
            missing = {"default_flag", "credit_score", "connection_type", "bnpl_provider"}.difference(data.columns)
            if missing:
                st.warning("Dataset is missing columns: " + ", ".join(sorted(missing)))
            elif data.empty:
                st.warning("The cleaned dataset is empty.")
            else:
                overall = float(data["default_flag"].mean() * 100)
                n_def = int((data["default_flag"] == 1).sum())
                low_credit = int((data["credit_score"] < 580).sum())

                kpis = [
                    ("Purchases", f"{len(data):,}", "All recorded transactions"),
                    ("Default rate", f"{overall:.1f}%", f"{n_def:,} defaulted purchases"),
                    ("Average credit score", f"{data['credit_score'].mean():.0f}", "Across all customers"),
                    ("Credit score below 580", f"{low_credit:,}", f"{100 * low_credit / len(data):.1f}% of purchases"),
                ]
                for col, (l, v, n) in zip(st.columns(4, gap="medium"), kpis):
                    col.markdown(f'<div class="kpi"><div class="l">{l}</div><div class="v">{v}</div>'
                                 f'<div class="n">{n}</div></div>', unsafe_allow_html=True)
                st.write("")

                bands = ["300–399", "400–499", "500–579", "580–649", "650–749", "750–850"]
                data = data.assign(score_band=pd.cut(
                    data["credit_score"], [299, 399, 499, 579, 649, 749, 850],
                    labels=bands, include_lowest=True))

                c1, c2 = st.columns(2, gap="large")
                with c1:
                    with st.container(border=True):
                        st.markdown("**Default rate by credit score**")
                        st.altair_chart(rate_chart(grouped_rate(data, "score_band"), "score_band",
                                                   order=bands, overall=overall, height=260),
                                        use_container_width=True)
                with c2:
                    with st.container(border=True):
                        st.markdown("**Default rate by connection type**")
                        st.altair_chart(rate_chart(grouped_rate(data, "connection_type"), "connection_type",
                                                   overall=overall, height=260),
                                        use_container_width=True)

                c3, c4 = st.columns(2, gap="large")
                with c3:
                    with st.container(border=True):
                        st.markdown("**Default rate by BNPL provider**")
                        st.altair_chart(rate_chart(grouped_rate(data, "bnpl_provider"), "bnpl_provider",
                                                   overall=overall, height=260),
                                        use_container_width=True)
                with c4:
                    with st.container(border=True):
                        st.markdown("**Credit score × connection type**")
                        heat = (data.groupby(["score_band", "connection_type"], observed=True)["default_flag"]
                                .agg(["mean", "size"]).reset_index())
                        heat.columns = ["band", "conn", "rate", "n"]
                        heat["rate"] *= 100
                        heat["band"] = heat["band"].astype(str)
                        base = alt.Chart(heat).encode(
                            x=alt.X("conn:N", title=None, axis=alt.Axis(labelAngle=0)),
                            y=alt.Y("band:N", sort=bands, title=None))
                        rect = base.mark_rect(cornerRadius=4, stroke="#fff", strokeWidth=2).encode(
                            color=alt.Color("rate:Q", title="Default %",
                                            scale=alt.Scale(range=["#E6F1EE", "#F3C9A0", RISK])),
                            tooltip=[alt.Tooltip("band:N", title="Credit band"),
                                     alt.Tooltip("conn:N", title="Connection"),
                                     alt.Tooltip("rate:Q", title="Default %", format=".1f"),
                                     alt.Tooltip("n:Q", title="Purchases", format=",")])
                        txt = base.mark_text(fontWeight="bold", fontSize=12, color=INK).encode(
                            text=alt.Text("rate:Q", format=".1f"))
                        st.altair_chart(style(rect + txt, 260), use_container_width=True)

                if "checkout_time_seconds" in data.columns:
                    with st.container(border=True):
                        st.markdown("**Default rate by checkout speed**")
                        tb = ["1–15 s", "16–30 s", "31–60 s", "61–120 s", "121+ s"]
                        data["speed"] = pd.cut(data["checkout_time_seconds"], [-np.inf, 15, 30, 60, 120, np.inf],
                                               labels=tb)
                        st.altair_chart(rate_chart(grouped_rate(data, "speed"), "speed", order=tb,
                                                   overall=overall, height=220), use_container_width=True)

                st.caption("The dashed line marks the portfolio average. These are descriptive patterns in "
                           "sample data, not causes or guarantees about future customers.")
        except Exception as exc:
            st.error(f"Could not read or chart the cleaned dataset: {exc}")

# ============================================================
# TAB 3: HISTORY
# ============================================================
with tab3:
    st.markdown('<div class="h2">Assessment history</div>', unsafe_allow_html=True)
    st.markdown('<div class="cap">Checks completed in this session.</div>', unsafe_allow_html=True)
    if not st.session_state["history"]:
        st.info("No checks yet. Run an assessment and it will be listed here.")
    else:
        table = pd.DataFrame(st.session_state["history"])
        m1, m2, m3 = st.columns(3)
        m1.metric("Checks", len(table))
        m2.metric("High-risk results", int((table["Result"] == "HIGH RISK").sum()))
        m3.metric("Average chance of default", f'{table["Chance of default %"].mean():.1f}%')

        with st.container(border=True):
            order = ["LOW RISK", "MEDIUM RISK", "HIGH RISK"]
            counts = table["Result"].value_counts().reindex(order, fill_value=0).reset_index()
            counts.columns = ["Result", "Checks"]
            ch = alt.Chart(counts).mark_bar(cornerRadiusEnd=4, size=22).encode(
                y=alt.Y("Result:N", sort=order, title=None),
                x=alt.X("Checks:Q", title="Checks", axis=alt.Axis(tickMinStep=1)),
                color=alt.Color("Result:N", legend=None,
                                scale=alt.Scale(domain=order, range=[SAFE, WATCH, RISK])),
                tooltip=["Result:N", "Checks:Q"])
            st.altair_chart(style(ch, 130), use_container_width=True)

        st.dataframe(table, use_container_width=True, hide_index=True)
        d1, d2 = st.columns(2)
        d1.download_button("Download history (CSV)", table.to_csv(index=False).encode("utf-8"),
                           "bnpl_checks.csv", "text/csv", use_container_width=True)
        if d2.button("Clear history", use_container_width=True):
            st.session_state["history"] = []
            st.session_state["last"] = None
            st.rerun()

# ---------- Explainer and footer ----------
with st.expander("How does this risk checker work?"):
    st.write(
        "The model was trained in the notebook on past BNPL purchases. It uses credit score, income, "
        "checkout time, BNPL provider and connection type to estimate the probability of default. "
        "The app applies the same engineered features and saved scaler before predicting. A probability "
        "at or above the cut-off is marked high risk."
    )
    st.warning(
        "This project uses sample, computer-generated data, so its patterns may not hold for real customers. "
        "Do not use it as the only basis for a lending or adverse decision."
    )

st.markdown('<div class="foot">BNPL Risk Desk · Decision support only, human review required</div>',
            unsafe_allow_html=True)
