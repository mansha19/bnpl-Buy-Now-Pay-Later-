import os
import math
import html
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

# ============================================================
# BNPL DEFAULT RISK CHECKER | Advanced FinTech Web UI
# Keeps the same trained model, feature engineering and scaler.
# ============================================================

st.set_page_config(
    page_title="BNPL Risk | FinTech Intelligence",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded",
)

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
    st.error("`bnpl_model.joblib` was not found. Keep it in the same folder as `app.py`.")
    st.stop()
except Exception as exc:
    st.error(f"Unable to load the saved model: {exc}")
    st.stop()

providers = [c.replace("bnpl_provider_", "") for c in columns if c.startswith("bnpl_provider_")]
connections = [c.replace("connection_type_", "") for c in columns if c.startswith("connection_type_")]

if not providers or not connections:
    st.error("The saved model does not contain provider or connection categories.")
    st.stop()


# ---------- Prediction: same feature preparation as the notebook ----------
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


def risk_details(score):
    if score >= cutoff:
        return "HIGH RISK", "🚨", "high", "Additional human review is recommended."
    if score >= cutoff / 2:
        return "MEDIUM RISK", "⚠️", "medium", "Review the application carefully."
    return "LOW RISK", "✓", "low", "The model estimates a comparatively lower risk."


def safe_text(value):
    return html.escape(str(value))


# ---------- Advanced website styling ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@500;600;700;800&display=swap');

:root {
  --ink: #20243a;
  --muted: #788198;
  --purple: #6957df;
  --purple-dark: #4336a8;
  --line: rgba(112, 105, 170, .16);
}
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.stApp {
  background:
    radial-gradient(circle at 8% 4%, rgba(125, 95, 230, .10), transparent 25%),
    radial-gradient(circle at 92% 12%, rgba(222, 91, 166, .08), transparent 24%),
    #f7f8fd;
}
.block-container { max-width: 1380px; padding-top: 1.35rem; padding-bottom: 3rem; }
#MainMenu, footer { visibility: hidden; }
[data-testid="stHeader"] { background: rgba(247,248,253,.78); }
[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #211c43 0%, #30245c 55%, #3b2863 100%);
  border-right: 1px solid rgba(255,255,255,.08);
}
[data-testid="stSidebar"] * { color: #f5f2ff !important; }
[data-testid="stSidebar"] hr { border-color: rgba(255,255,255,.15); }
[data-testid="stSidebar"] [data-testid="stRadio"] label { color: #f5f2ff !important; }

.hero {
  position: relative; overflow: hidden; isolation: isolate;
  padding: 34px 38px; border-radius: 25px; color: white; margin-bottom: 23px;
  background: linear-gradient(115deg, #4538b5 0%, #7352d6 48%, #c34d9b 100%);
  box-shadow: 0 18px 42px rgba(82, 61, 173, .23);
  animation: riseIn .75s cubic-bezier(.2,.8,.2,1) both;
}
.hero:before, .hero:after {
  content: ""; position: absolute; z-index: -1; border-radius: 50%;
  border: 1px solid rgba(255,255,255,.18);
}
.hero:before {
  width: 310px; height: 310px; right: 7%; top: -205px;
  box-shadow: 0 0 0 28px rgba(255,255,255,.035), 0 0 0 58px rgba(255,255,255,.025);
  animation: float 8s ease-in-out infinite;
}
.hero:after {
  width: 180px; height: 180px; right: 20%; bottom: -140px;
  box-shadow: 0 0 0 22px rgba(255,255,255,.035);
  animation: float 10s ease-in-out infinite reverse;
}
.hero-kicker { font-size: .72rem; letter-spacing: 2.2px; text-transform: uppercase;
  font-weight: 800; color: #e2d9ff; margin-bottom: 10px; }
.hero h1 { font-family: 'Manrope',sans-serif; font-size: clamp(1.8rem,3vw,2.55rem);
  font-weight: 800; line-height: 1.14; color: white; margin: 0; }
.hero p { color: rgba(255,255,255,.91); font-size: 1rem; max-width: 690px; margin: 11px 0 0; }
.hero-pills { display:flex; flex-wrap:wrap; gap:9px; margin-top:19px; }
.pill { display:inline-flex; align-items:center; gap:6px; padding:7px 13px;
  border:1px solid rgba(255,255,255,.22); background:rgba(255,255,255,.14);
  backdrop-filter:blur(8px); border-radius:30px; font-size:.78rem; color:white; }

.section-heading { font-family:'Manrope',sans-serif; font-size:1.16rem;
  font-weight:800; color:var(--ink); margin:17px 0 4px; }
.section-caption { color:var(--muted); font-size:.87rem; margin-bottom:13px; }
div[data-testid="stVerticalBlockBorderWrapper"] {
  background:rgba(255,255,255,.86); border:1px solid var(--line) !important;
  border-radius:18px !important; box-shadow:0 7px 24px rgba(49,42,100,.045);
  transition:transform .22s ease, box-shadow .22s ease;
}
div[data-testid="stVerticalBlockBorderWrapper"]:hover {
  box-shadow:0 12px 30px rgba(49,42,100,.075);
}
div[data-testid="stMetric"] {
  background:rgba(255,255,255,.94); border:1px solid var(--line);
  border-radius:16px; padding:15px 17px; box-shadow:0 6px 20px rgba(49,42,100,.045);
  transition:transform .2s ease, box-shadow .2s ease;
}
div[data-testid="stMetric"]:hover { transform:translateY(-3px); box-shadow:0 12px 25px rgba(49,42,100,.09); }
div[data-testid="stMetricLabel"] { color:var(--muted); font-size:.8rem; }
div[data-testid="stMetricValue"] { color:var(--ink); font-family:'Manrope',sans-serif; font-weight:800; }

.kpi { padding:18px 16px; border:1px solid var(--line); border-radius:16px;
  background:linear-gradient(145deg,#fff,#faf9ff); text-align:center;
  box-shadow:0 7px 20px rgba(49,42,100,.045); transition:transform .2s ease; }
.kpi:hover { transform:translateY(-4px); }
.kpi .v { font-family:'Manrope',sans-serif; font-size:1.7rem; font-weight:800; color:#30285d; }
.kpi .l { color:var(--muted); font-size:.78rem; margin-top:3px; }

.result-card { padding:22px; border-radius:20px; border:1px solid;
  animation:riseIn .55s ease both; box-shadow:0 10px 28px rgba(49,42,100,.055); }
.result-low { background:linear-gradient(145deg,#f2fff8,#e8f8ef); border-color:#a9dfbf; }
.result-mid { background:linear-gradient(145deg,#fffaf0,#fff3d9); border-color:#f0d18e; }
.result-high { background:linear-gradient(145deg,#fff5f5,#ffe9e9); border-color:#efb2b2; }
.level { font-family:'Manrope',sans-serif; font-size:1.45rem; font-weight:800; color:#27243e; }
.sub { color:#62677c; margin-top:5px; }
.factor { padding:12px 14px; border-radius:13px; margin-bottom:9px;
  background:rgba(255,255,255,.88); border:1px solid var(--line); color:#42465c;
  box-shadow:0 4px 13px rgba(49,42,100,.035); transition:transform .2s ease; }
.factor:hover { transform:translateX(4px); }

.stButton > button[kind="primary"] {
  background:linear-gradient(100deg,#5749cb,#9651c8); border:0; color:white;
  border-radius:12px; min-height:46px; font-weight:800;
  box-shadow:0 8px 18px rgba(92,69,195,.20); transition:transform .2s ease,filter .2s ease;
}
.stButton > button[kind="primary"]:hover { filter:brightness(1.06); transform:translateY(-2px); }
.stButton > button { border-radius:11px; transition:transform .2s ease; }
.stButton > button:hover { transform:translateY(-1px); }
.stTabs [data-baseweb="tab-list"] { gap:8px; border-bottom:1px solid var(--line); }
.stTabs [data-baseweb="tab"] { padding:12px 17px; border-radius:11px 11px 0 0; font-weight:700; }
.stProgress > div > div > div > div { background:linear-gradient(90deg,#22c55e,#f5ad35,#ed5757); }
div[data-testid="stAlert"] { border-radius:13px; }
.footer { text-align:center; color:#9699aa; font-size:.82rem; margin-top:38px; }
.small-label { color:#85899b; font-size:.75rem; letter-spacing:1px; font-weight:700; }

@keyframes riseIn { from {opacity:0; transform:translateY(13px)} to {opacity:1; transform:translateY(0)} }
@keyframes float { 0%,100% {transform:translateY(0)} 50% {transform:translateY(16px)} }
@media (prefers-reduced-motion: reduce) {
  *, *:before, *:after { animation:none !important; transition:none !important; }
}
@media (max-width:700px) {
  .block-container { padding-left:1rem; padding-right:1rem; }
  .hero { padding:24px 21px; border-radius:19px; }
}
</style>
""", unsafe_allow_html=True)

# ---------- Session state ----------
if "history" not in st.session_state:
    st.session_state["history"] = []
if "last" not in st.session_state:
    st.session_state["last"] = None

# ---------- Sidebar ----------
with st.sidebar:
    st.markdown("## 💳 BNPL Studio")
    st.caption("RISK INTELLIGENCE PLATFORM")
    st.divider()
    st.markdown("### ⚙️ Quick start")
    preset = st.radio(
        "Fill the form with",
        ["Custom customer", "Safe example", "Risky example"],
        help="Choose a sample profile or enter your own customer details.",
    )
    st.caption("Sample profiles prefill the input fields.")
    st.divider()
    st.markdown("### 📏 Risk bands")
    st.markdown(
        "🟢 **Low risk**  \nBelow " + str(round(cutoff / 2, 3)) + "\n\n"
        "🟠 **Medium risk**  \n" + str(round(cutoff / 2, 3)) + " to " + str(cutoff) + "\n\n"
        "🔴 **High risk**  \n" + str(cutoff) + " or more"
    )
    st.divider()
    st.markdown("### 🤖 Model details")
    st.caption("Model: " + model_name)
    st.caption("Decision cut-off: " + str(cutoff))
    st.warning("Prototype trained on sample data. Use as decision support, not as an automated lending decision.")

# ---------- Hero ----------
st.markdown(
    '<div class="hero">'
    '<div class="hero-kicker">FINTECH INTELLIGENCE PLATFORM</div>'
    '<h1>BNPL Default Risk Checker</h1>'
    '<p>Understand customer default probability with machine learning. Explore risk signals, compare what-if scenarios, and inspect patterns in your training data.</p>'
    '<div class="hero-pills">'
    '<span class="pill">🤖 ' + safe_text(model_name) + '</span>'
    '<span class="pill">🎯 Cut-off ' + safe_text(cutoff) + '</span>'
    '<span class="pill">🧪 Sample data</span>'
    '<span class="pill">⚡ Live prediction</span>'
    '</div></div>',
    unsafe_allow_html=True,
)

# ---------- Profile defaults ----------
if preset == "Safe example":
    start = {"credit": 720, "income": 85000, "checkout": 75, "provider": "Affirm", "connection": "WiFi"}
elif preset == "Risky example":
    start = {"credit": 520, "income": 32000, "checkout": 10, "provider": "Afterpay", "connection": "VPN"}
else:
    start = {"credit": 650, "income": 60000, "checkout": 60, "provider": providers[0], "connection": connections[0]}

# Reset values when the selected preset changes.
def apply_preset():
    if preset == "Safe example":
        values = {"credit": 720, "income": 85000, "checkout": 75, "provider": "Affirm", "connection": "WiFi"}
    elif preset == "Risky example":
        values = {"credit": 520, "income": 32000, "checkout": 10, "provider": "Afterpay", "connection": "VPN"}
    else:
        values = {"credit": 650, "income": 60000, "checkout": 60, "provider": providers[0], "connection": connections[0]}
    st.session_state["credit_input"] = values["credit"]
    st.session_state["income_input"] = values["income"]
    st.session_state["checkout_input"] = values["checkout"]
    st.session_state["provider_input"] = values["provider"] if values["provider"] in providers else providers[0]
    st.session_state["connection_input"] = values["connection"] if values["connection"] in connections else connections[0]

if "active_preset" not in st.session_state:
    st.session_state["active_preset"] = preset
elif st.session_state["active_preset"] != preset:
    apply_preset()
    st.session_state["active_preset"] = preset

# Initialize input state before widgets.
for key, value in [
    ("credit_input", start["credit"]),
    ("income_input", start["income"]),
    ("checkout_input", start["checkout"]),
    ("provider_input", start["provider"] if start["provider"] in providers else providers[0]),
    ("connection_input", start["connection"] if start["connection"] in connections else connections[0]),
]:
    if key not in st.session_state:
        st.session_state[key] = value

tab1, tab2, tab3 = st.tabs(["🔍  Check Risk", "📊  Data Insights", "📜  History"])

# ============================================================
# TAB 1: CHECK RISK
# ============================================================
with tab1:
    st.markdown('<div class="section-heading">Customer assessment</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-caption">Enter customer details to calculate a machine-learning risk estimate.</div>', unsafe_allow_html=True)

    with st.container(border=True):
        st.markdown("**01 · Financial profile**")
        c1, c2, c3 = st.columns(3, gap="large")
        with c1:
            credit_score = st.slider("Credit score", 300, 850, key="credit_input")
            annual_income = st.number_input("Annual income (₹)", 10000, 500000, step=1000, key="income_input")
        with c2:
            checkout_time = st.slider("Checkout time (seconds)", 1, 180, key="checkout_input")
            provider = st.selectbox("BNPL provider", providers, key="provider_input")
        with c3:
            st.markdown("**Connection profile**")
            connection = st.radio("Connection type", connections, key="connection_input", horizontal=True)
            st.caption("Derived features include low-credit, VPN interaction and fast-checkout flags.")
        st.divider()
        btn_col, note_col = st.columns([1, 2], vertical_alignment="center")
        with btn_col:
            check = st.button("⚡  Analyse customer risk", type="primary", use_container_width=True)
        with note_col:
            st.caption("Uses your existing saved model and scaler. The model is not retrained.")

    if check:
        try:
            score = predict_risk(credit_score, annual_income, checkout_time, provider, connection)
            st.session_state["last"] = {
                "score": score, "credit_score": credit_score, "annual_income": annual_income,
                "checkout_time": checkout_time, "provider": provider, "connection": connection,
            }
            if score >= cutoff:
                decision = "HIGH RISK"
            elif score >= cutoff / 2:
                decision = "MEDIUM RISK"
            else:
                decision = "LOW RISK"
            st.session_state["history"].append({
                "Credit score": credit_score, "Income": annual_income, "Checkout (s)": checkout_time,
                "Provider": provider, "Connection": connection,
                "Chance of default %": round(100 * score, 1), "Result": decision,
            })
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")

    last = st.session_state["last"]
    if last is None:
        st.info("👆 Complete the customer profile and select **Analyse customer risk** to view the result.")
    else:
        score = last["score"]
        percent = round(100 * score, 1)

        if score >= cutoff:
            css, level, icon, advice = "result-high", "HIGH RISK", "🚨", "Needs an extra check before approval."
        elif score >= cutoff / 2:
            css, level, icon, advice = "result-mid", "MEDIUM RISK", "⚠️", "Below the cut-off, but keep an eye on this customer."
        else:
            css, level, icon, advice = "result-low", "LOW RISK", "✅", "Looks like a normal customer."

        # Original half-circle gauge, with the cut-off marker.
        frac = min(max(score / 0.5, 0.0), 1.0)
        cut_frac = min(max(cutoff / 0.5, 0.0), 1.0)
        nx = 110 - 72 * math.cos(math.pi * frac)
        ny = 110 - 72 * math.sin(math.pi * frac)
        tx1 = 110 - 78 * math.cos(math.pi * cut_frac)
        ty1 = 110 - 78 * math.sin(math.pi * cut_frac)
        tx2 = 110 - 102 * math.cos(math.pi * cut_frac)
        ty2 = 110 - 102 * math.sin(math.pi * cut_frac)
        gauge = (
            '<svg viewBox="0 0 220 135" style="width:100%;max-width:340px;display:block;margin:auto">'
            '<defs><linearGradient id="riskGradient" x1="0" x2="1">'
            '<stop offset="0%" stop-color="#22c55e"/><stop offset="45%" stop-color="#f59e0b"/>'
            '<stop offset="100%" stop-color="#ef4444"/></linearGradient></defs>'
            '<path d="M 20 110 A 90 90 0 0 1 200 110" fill="none" stroke="url(#riskGradient)" stroke-width="16" stroke-linecap="round"/>'
            '<line x1="' + str(round(tx1, 1)) + '" y1="' + str(round(ty1, 1)) + '" x2="' + str(round(tx2, 1)) +
            '" y2="' + str(round(ty2, 1)) + '" stroke="#6b7280" stroke-width="3"/>'
            '<line x1="110" y1="110" x2="' + str(round(nx, 1)) + '" y2="' + str(round(ny, 1)) +
            '" stroke="#6554d9" stroke-width="5" stroke-linecap="round"/>'
            '<circle cx="110" cy="110" r="8" fill="#6554d9"/>'
            '<text x="20" y="130" font-size="9" fill="gray" text-anchor="middle">0%</text>'
            '<text x="200" y="130" font-size="9" fill="gray" text-anchor="middle">50%+</text>'
            '</svg>'
        )

        st.markdown('<div class="section-heading">Prediction overview</div>', unsafe_allow_html=True)
        left, right = st.columns([1, 1], gap="large")
        with left:
            st.markdown(
                '<div class="result-card ' + css + '" style="text-align:center">' + gauge +
                '<div style="font-family:Manrope,sans-serif;font-size:3rem;font-weight:800;line-height:1.1;color:#28243f">' +
                str(percent) + '%</div>'
                '<div class="level">' + icon + ' ' + level + '</div>'
                '<div class="sub">' + advice + '</div>'
                '<div class="sub" style="font-size:.78rem">Grey marker = model cut-off (' + str(cutoff) + ')</div>'
                '</div>',
                unsafe_allow_html=True,
            )
        with right:
            st.markdown('<div class="section-heading">🔎 What affects this result?</div>', unsafe_allow_html=True)
            factors = []
            if last["credit_score"] < 580:
                factors.append(("⚠️", "Credit score is below 580. This is the strongest risk sign in the data."))
            else:
                factors.append(("✅", "Credit score is 580 or more. The sample data reports a lower default rate in this range."))
            if last["connection"] == "VPN" and last["credit_score"] < 580:
                factors.append(("⚠️", "VPN together with a low credit score is a higher-risk combination in the sample data."))
            elif last["connection"] == "VPN":
                factors.append(("⚠️", "The customer uses a VPN. VPN users default more often in the sample data."))
            else:
                factors.append(("✅", "No VPN connection is selected."))
            if last["checkout_time"] <= 15:
                factors.append(("⚠️", "Very fast checkout (15 seconds or less) is slightly riskier in the model."))
            if last["provider"] == "Afterpay":
                factors.append(("⚠️", "Afterpay has a slightly higher default rate in the sample data."))
            for factor_icon, factor_text in factors:
                st.markdown('<div class="factor">' + factor_icon + ' &nbsp;' + safe_text(factor_text) + '</div>', unsafe_allow_html=True)
            st.caption("Explanations above describe configured input patterns; they are not SHAP explanations or proof of causation.")

        st.markdown('<div class="section-heading">🧪 Scenario simulator · What if?</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-caption">Change one input at a time and compare the model outputs.</div>', unsafe_allow_html=True)
        what_if = []
        if last["credit_score"] < 580:
            what_if.append(("Credit score was 600", predict_risk(
                600, last["annual_income"], last["checkout_time"], last["provider"], last["connection"])))
        if last["connection"] == "VPN" and "WiFi" in connections:
            what_if.append(("No VPN (WiFi)", predict_risk(
                last["credit_score"], last["annual_income"], last["checkout_time"], last["provider"], "WiFi")))
        if last["checkout_time"] <= 15:
            what_if.append(("Checkout took 60 seconds", predict_risk(
                last["credit_score"], last["annual_income"], 60, last["provider"], last["connection"])))
        if last["provider"] == "Afterpay" and "Affirm" in providers:
            what_if.append(("Provider was Affirm", predict_risk(
                last["credit_score"], last["annual_income"], last["checkout_time"], "Affirm", last["connection"])))

        if not what_if:
            st.success("No configured what-if scenarios apply to this customer profile.")
        else:
            cols = st.columns(len(what_if))
            for col, (scenario_name, scenario_score) in zip(cols, what_if):
                new_percent = round(100 * scenario_score, 1)
                col.metric(
                    scenario_name,
                    str(new_percent) + "%",
                    delta=str(round(new_percent - percent, 1)) + " percentage points",
                    delta_color="inverse",
                )

# ============================================================
# TAB 2: DATA INSIGHTS
# ============================================================
with tab2:
    st.markdown('<div class="section-heading">📊 Data analytics overview</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-caption">A visual snapshot of customer purchases, default behaviour and risk patterns in your cleaned dataset.</div>',
        unsafe_allow_html=True,
    )

    if os.path.exists("bnpl_dataset_cleaned.csv"):
        try:
            data = pd.read_csv("bnpl_dataset_cleaned.csv")
            required = {"default_flag", "credit_score", "connection_type", "bnpl_provider"}
            missing = required.difference(data.columns)

            if missing:
                st.warning("Dataset is missing columns: " + ", ".join(sorted(missing)))
            elif data.empty:
                st.warning("The cleaned dataset is empty.")
            else:
                total_purchases = len(data)
                default_rate = float(data["default_flag"].mean() * 100)
                non_default_rate = 100 - default_rate
                unique_providers = data["bnpl_provider"].nunique()
                high_risk_credit = int((data["credit_score"] < 580).sum())

                # KPI overview cards
                st.markdown("#### Performance snapshot")
                k1, k2, k3, k4 = st.columns(4, gap="medium")
                kpis = [
                    (k1, "🛒", format(total_purchases, ","), "Total purchases", "All recorded transactions"),
                    (k2, "⚠️", f"{default_rate:.1f}%", "Default rate", "Share marked as default"),
                    (k3, "🏦", str(unique_providers), "BNPL providers", "Providers in this dataset"),
                    (k4, "📉", format(high_risk_credit, ","), "Credit score < 580", "Customers below threshold"),
                ]
                for col, icon, value, label, note in kpis:
                    col.markdown(
                        '<div class="kpi" style="min-height:126px;text-align:left">'
                        '<div style="font-size:1.05rem">' + icon + '</div>'
                        '<div class="v" style="font-size:1.75rem;margin-top:7px">' + value + '</div>'
                        '<div class="l" style="font-weight:800;color:#45415f">' + label + '</div>'
                        '<div style="font-size:.70rem;color:#9699aa;margin-top:5px">' + note + '</div>'
                        '</div>',
                        unsafe_allow_html=True,
                    )

                st.markdown("<br>", unsafe_allow_html=True)
                st.markdown("#### Customer risk patterns")

                # Build consistent, lightweight Matplotlib charts.
                plt.rcParams.update({
                    "font.family": "DejaVu Sans",
                    "font.size": 9,
                    "axes.titlesize": 11,
                    "axes.titleweight": "bold",
                    "axes.labelcolor": "#73788d",
                    "text.color": "#34324d",
                    "xtick.color": "#777d91",
                    "ytick.color": "#777d91",
                })

                purple = "#7059d9"
                pink = "#c45aab"
                teal = "#38a69a"
                amber = "#e7a744"
                grid = "#e9e8f2"

                chart1, chart2 = st.columns(2, gap="large")

                # Credit score bands
                with chart1:
                    with st.container(border=True):
                        st.markdown("**Default rate by credit score**")
                        score_bins = pd.cut(
                            data["credit_score"],
                            [299, 399, 499, 579, 649, 749, 850],
                            labels=["300–399", "400–499", "500–579", "580–649", "650–749", "750–850"],
                            include_lowest=True,
                        )
                        score_rates = (
                            data.assign(score_band=score_bins)
                            .groupby("score_band", observed=False)["default_flag"]
                            .mean().mul(100).dropna()
                        )
                        fig, ax = plt.subplots(figsize=(6.2, 3.45))
                        fig.patch.set_alpha(0)
                        ax.set_facecolor("#ffffff")
                        bars = ax.barh(
                            [str(x) for x in score_rates.index],
                            score_rates.values,
                            color=[pink if str(x).startswith(("300", "400", "500")) else purple for x in score_rates.index],
                            height=.58,
                        )
                        ax.invert_yaxis()
                        ax.set_xlabel("Default rate (%)", labelpad=8)
                        ax.grid(axis="x", color=grid, linewidth=.8)
                        ax.set_axisbelow(True)
                        ax.spines[["top", "right", "left"]].set_visible(False)
                        ax.spines["bottom"].set_color(grid)
                        ax.tick_params(axis="y", length=0, pad=8)
                        ax.tick_params(axis="x", length=0)
                        ax.set_xlim(0, max(5, float(score_rates.max()) * 1.22))
                        for bar, val in zip(bars, score_rates.values):
                            ax.text(val + max(score_rates.max(), 1) * .025, bar.get_y() + bar.get_height()/2,
                                    f"{val:.1f}%", va="center", fontsize=8, fontweight="bold", color="#49445f")
                        fig.tight_layout()
                        st.pyplot(fig, use_container_width=True)
                        plt.close(fig)
                        st.caption("Compare observed defaults across credit-score ranges.")

                # Connection type
                with chart2:
                    with st.container(border=True):
                        st.markdown("**Default rate by connection type**")
                        connection_rates = (
                            data.groupby("connection_type", dropna=False)["default_flag"]
                            .mean().mul(100).sort_values(ascending=True)
                        )
                        fig, ax = plt.subplots(figsize=(6.2, 3.45))
                        fig.patch.set_alpha(0)
                        ax.set_facecolor("#ffffff")
                        bars = ax.barh(
                            [str(x) for x in connection_rates.index],
                            connection_rates.values,
                            color=[teal if str(x).upper() != "VPN" else amber for x in connection_rates.index],
                            height=.48,
                        )
                        ax.set_xlabel("Default rate (%)", labelpad=8)
                        ax.grid(axis="x", color=grid, linewidth=.8)
                        ax.set_axisbelow(True)
                        ax.spines[["top", "right", "left"]].set_visible(False)
                        ax.spines["bottom"].set_color(grid)
                        ax.tick_params(axis="y", length=0, pad=8)
                        ax.tick_params(axis="x", length=0)
                        ax.set_xlim(0, max(5, float(connection_rates.max()) * 1.22))
                        for bar, val in zip(bars, connection_rates.values):
                            ax.text(val + max(connection_rates.max(), 1) * .025, bar.get_y() + bar.get_height()/2,
                                    f"{val:.1f}%", va="center", fontsize=8, fontweight="bold", color="#49445f")
                        fig.tight_layout()
                        st.pyplot(fig, use_container_width=True)
                        plt.close(fig)
                        st.caption("Compare default rates across the connection categories.")

                # Provider performance
                with st.container(border=True):
                    st.markdown("**Default rate by BNPL provider**")
                    provider_rates = (
                        data.groupby("bnpl_provider", dropna=False)["default_flag"]
                        .mean().mul(100).sort_values(ascending=True)
                    )
                    fig, ax = plt.subplots(figsize=(10, 3.3))
                    fig.patch.set_alpha(0)
                    ax.set_facecolor("#ffffff")
                    bars = ax.barh(
                        [str(x) for x in provider_rates.index],
                        provider_rates.values,
                        color=[purple, pink, teal, amber][:len(provider_rates)] if len(provider_rates) <= 4
                              else [purple] * len(provider_rates),
                        height=.55,
                    )
                    ax.set_xlabel("Default rate (%)", labelpad=8)
                    ax.grid(axis="x", color=grid, linewidth=.8)
                    ax.set_axisbelow(True)
                    ax.spines[["top", "right", "left"]].set_visible(False)
                    ax.spines["bottom"].set_color(grid)
                    ax.tick_params(axis="y", length=0, pad=8)
                    ax.tick_params(axis="x", length=0)
                    ax.set_xlim(0, max(5, float(provider_rates.max()) * 1.18))
                    for bar, val in zip(bars, provider_rates.values):
                        ax.text(val + max(provider_rates.max(), 1) * .025, bar.get_y() + bar.get_height()/2,
                                f"{val:.1f}%", va="center", fontsize=8, fontweight="bold", color="#49445f")
                    fig.tight_layout()
                    st.pyplot(fig, use_container_width=True)
                    plt.close(fig)
                    st.caption("Provider-level comparison based on the cleaned dataset.")

                # Overall outcome composition
                st.markdown("#### Purchase outcome composition")
                outcome_col, insight_col = st.columns([1, 1], gap="large")
                with outcome_col:
                    with st.container(border=True):
                        st.markdown("**Defaults vs non-defaults**")
                        fig, ax = plt.subplots(figsize=(5.1, 3.25))
                        fig.patch.set_alpha(0)
                        wedges, _ = ax.pie(
                            [non_default_rate, default_rate],
                            startangle=90,
                            counterclock=False,
                            colors=[teal, pink],
                            wedgeprops={"width": .34, "edgecolor": "white", "linewidth": 3},
                        )
                        ax.text(0, .06, f"{default_rate:.1f}%", ha="center", va="center",
                                fontsize=20, fontweight="bold", color="#302b50")
                        ax.text(0, -.18, "Default rate", ha="center", va="center",
                                fontsize=9, color="#85899b")
                        ax.legend(
                            wedges, ["Non-default", "Default"],
                            loc="lower center", bbox_to_anchor=(.5, -.10),
                            ncol=2, frameon=False, fontsize=8,
                        )
                        ax.set_aspect("equal")
                        fig.tight_layout()
                        st.pyplot(fig, use_container_width=True)
                        plt.close(fig)
                with insight_col:
                    with st.container(border=True):
                        st.markdown("**Dataset at a glance**")
                        st.metric("Non-default purchases", f"{int((data['default_flag'] == 0).sum()):,}")
                        st.metric("Default purchases", f"{int((data['default_flag'] == 1).sum()):,}")
                        st.metric("Average credit score", f"{data['credit_score'].mean():.0f}")
                        st.caption("These are descriptive statistics from the uploaded cleaned dataset.")

                st.caption(
                    "Note: These charts describe patterns in the sample dataset. "
                    "They do not establish causation or guarantee future customer behaviour."
                )

        except Exception as exc:
            st.error(f"Could not read or visualize the cleaned dataset: {exc}")
    else:
        st.info("Place `bnpl_dataset_cleaned.csv` beside `app.py` to display these analytics.")
# ============================================================
# TAB 3: HISTORY
# ============================================================
with tab3:
    st.markdown('<div class="section-heading">📜 Assessment history</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-caption">Risk checks completed during this Streamlit session.</div>', unsafe_allow_html=True)
    if len(st.session_state["history"]) == 0:
        st.info("No checks yet. Your completed assessments will appear here.")
    else:
        table = pd.DataFrame(st.session_state["history"])
        h1, h2, h3 = st.columns(3)
        h1.metric("Total checks", len(table))
        h2.metric("High-risk results", int((table["Result"] == "HIGH RISK").sum()))
        h3.metric("Average default probability", f'{table["Chance of default %"].mean():.1f}%')
        with st.container(border=True):
            st.dataframe(table, use_container_width=True, hide_index=True)
        d1, d2 = st.columns(2)
        d1.download_button(
            "⬇️ Download history as CSV",
            table.to_csv(index=False).encode("utf-8"),
            "bnpl_checks.csv",
            "text/csv",
            use_container_width=True,
        )
        if d2.button("🗑️ Clear history", use_container_width=True):
            st.session_state["history"] = []
            st.session_state["last"] = None
            st.rerun()

# ---------- Explainer and footer ----------
with st.expander("ℹ️ How does this risk checker work?"):
    st.write(
        "The model was trained in the notebook on past BNPL purchases. It looks at credit score, "
        "income, checkout time, BNPL provider and connection type, then estimates the probability "
        "of default. The app applies the same engineered features and saved scaler before prediction. "
        "If the probability is at or above the configured cut-off, the customer is marked as high risk."
    )
    st.warning(
        "This project uses sample / computer-generated data. Its patterns may not generalize to real customers. "
        "Do not use this prototype as the sole basis for lending or adverse customer decisions."
    )

st.markdown(
    '<div class="footer">BNPL Risk Intelligence · Built with Streamlit & Machine Learning · '
    'Decision support only — human review required</div>',
    unsafe_allow_html=True,
)
