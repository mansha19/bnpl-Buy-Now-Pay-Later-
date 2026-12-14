import os
import math
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="BNPL Default Risk Checker", page_icon="💳", layout="wide")

# ---------- Load the saved model (made in the notebook, Step 12) ----------
@st.cache_resource
def load_saved_model():
    return joblib.load("bnpl_model.joblib")

try:
    saved = load_saved_model()
except FileNotFoundError:
    st.error("Model file not found. Make sure bnpl_model.joblib is in the same folder as app.py.")
    st.stop()
except Exception as exc:
    st.error(f"Could not load bnpl_model.joblib: {exc}")
    st.stop()
model = saved["model"]
scaler = saved["scaler"]
columns = saved["columns"]
cont_cols = saved["cont_cols"]
cutoff = saved["cutoff"]
model_name = saved["model_name"]

providers = [c.replace("bnpl_provider_", "") for c in columns if c.startswith("bnpl_provider_")]
connections = [c.replace("connection_type_", "") for c in columns if c.startswith("connection_type_")]


def predict_risk(credit_score, annual_income, checkout_time, provider, connection):
    # Same preparation as the notebook, then the chance of default (0 to 1)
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


# ---------- Style ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap');

:root {
  --ink: #20243a;
  --muted: #747b91;
  --line: rgba(110, 105, 160, .16);
  --purple: #6556d9;
}
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.stApp { background: #f7f7fc; }
.block-container { max-width: 1280px; padding-top: 1.5rem; padding-bottom: 3rem; }
#MainMenu, footer { visibility: hidden; }
[data-testid="stSidebar"] { background: #211d3c; }
[data-testid="stSidebar"] * { color: #f3f1ff !important; }
[data-testid="stSidebar"] hr { border-color: rgba(255,255,255,.14); }
[data-testid="stSidebar"] [data-testid="stRadio"] label { color: #f3f1ff !important; }

.hero {
  background: linear-gradient(120deg, #5146c8 0%, #7654d8 52%, #c04c9b 100%);
  padding: 30px 34px; border-radius: 21px; color: white; margin-bottom: 22px;
  box-shadow: 0 12px 30px rgba(91, 72, 190, .20);
  animation: fade .55s ease;
}
.hero h1 { font-family: 'Plus Jakarta Sans', sans-serif; margin: 0; font-size: 2.05rem;
  line-height: 1.2; color: white; font-weight: 800; }
.hero p { margin: 9px 0 0; color: rgba(255,255,255,.93); font-size: 1rem; }
.pill { display: inline-block; background: rgba(255,255,255,.18);
  border: 1px solid rgba(255,255,255,.16); padding: 5px 12px; border-radius: 20px;
  font-size: .8rem; margin: 13px 8px 0 0; color: white; }

.section { font-family: 'Plus Jakarta Sans', sans-serif; font-size: 1.12rem;
  font-weight: 800; color: var(--ink); margin: 18px 0 9px; }
.kpi { padding: 17px 18px; border-radius: 15px; background: white; text-align: center;
  border: 1px solid var(--line); box-shadow: 0 5px 18px rgba(38,35,80,.045); }
.kpi .v { font-family: 'Plus Jakarta Sans', sans-serif; font-size: 1.65rem;
  font-weight: 800; color: #292747; }
.kpi .l { font-size: .8rem; color: var(--muted); margin-top: 3px; }

.result-card { padding: 20px; border-radius: 18px; border: 1px solid; animation: fade .45s ease;
  box-shadow: 0 7px 22px rgba(38,35,80,.045); }
.result-low { background: #f0fbf5; border-color: #9bd9b5; }
.result-mid { background: #fff9ed; border-color: #f0cf87; }
.result-high { background: #fff2f2; border-color: #edaaaa; }
.level { font-family: 'Plus Jakarta Sans', sans-serif; font-size: 1.42rem;
  font-weight: 800; color: #25243b; margin-top: 7px; }
.sub { color: #62677b; margin-top: 5px; }
.factor { padding: 12px 14px; border-radius: 12px; margin-bottom: 9px;
  background: white; border: 1px solid var(--line); color: #42465b;
  box-shadow: 0 3px 10px rgba(38,35,80,.025); }
.footer { text-align: center; color: #9294a5; font-size: .82rem; margin-top: 34px; }

div[data-testid="stVerticalBlockBorderWrapper"] {
  border-color: var(--line) !important; border-radius: 16px !important;
  background: rgba(255,255,255,.92);
}
div[data-testid="stMetric"] {
  background: white; border: 1px solid var(--line); border-radius: 14px;
  padding: 13px 15px; box-shadow: 0 4px 14px rgba(38,35,80,.035);
}
div[data-testid="stMetricLabel"] { color: var(--muted); }
div[data-testid="stMetricValue"] { color: var(--ink); font-family: 'Plus Jakarta Sans', sans-serif; }
.stButton > button[kind="primary"] {
  background: linear-gradient(100deg, #5a4bd0, #8a4fc4); color: white;
  border: 0; border-radius: 11px; min-height: 44px; font-weight: 700;
  box-shadow: 0 6px 15px rgba(91,72,190,.18);
}
.stButton > button { border-radius: 10px; }
.stTabs [data-baseweb="tab-list"] { gap: 8px; border-bottom: 1px solid var(--line); }
.stTabs [data-baseweb="tab"] { padding: 11px 16px; border-radius: 10px 10px 0 0; }
.stProgress > div > div > div > div { background: linear-gradient(90deg,#22c55e,#f59e0b,#ef4444); }
div[data-testid="stAlert"] { border-radius: 12px; }
@keyframes fade { from {opacity:0; transform:translateY(7px)} to {opacity:1; transform:translateY(0)} }
@media (max-width: 700px) {
  .block-container { padding-left: 1rem; padding-right: 1rem; }
  .hero { padding: 23px 20px; }
  .hero h1 { font-size: 1.55rem; }
}
</style>
""", unsafe_allow_html=True)

st.markdown(
    '<div class="hero"><h1>💳 BNPL Default Risk Checker</h1>'
    '<p>Check how likely a Buy Now Pay Later customer is to miss the payment.</p>'
    '<span class="pill">🤖 ' + model_name + '</span>'
    '<span class="pill">🎯 Cut-off ' + str(cutoff) + '</span>'
    '<span class="pill">🧪 Sample data</span></div>',
    unsafe_allow_html=True)

if "history" not in st.session_state:
    st.session_state["history"] = []
if "last" not in st.session_state:
    st.session_state["last"] = None

# ---------- Sidebar ----------
with st.sidebar:
    st.header("⚙️ Quick start")
    preset = st.radio("Fill the form with", ["Custom customer", "Safe example", "Risky example"])
    st.caption("Pick an example to fill the form, or choose Custom to type your own.")
    st.divider()
    st.subheader("📏 Risk levels")
    st.markdown("🟢 **Low:** below " + str(round(cutoff / 2, 3)) + "  \n"
                "🟠 **Medium:** " + str(round(cutoff / 2, 3)) + " to " + str(cutoff) + "  \n"
                "🔴 **High:** " + str(cutoff) + " or more")
    st.divider()
    st.caption("This model learned from computer-made sample data. It gives a risk score, "
               "not a final decision.")

if preset == "Safe example":
    start = {"credit": 720, "income": 85000, "checkout": 75, "provider": "Affirm", "connection": "WiFi"}
elif preset == "Risky example":
    start = {"credit": 520, "income": 32000, "checkout": 10, "provider": "Afterpay", "connection": "VPN"}
else:
    start = {"credit": 650, "income": 60000, "checkout": 60, "provider": providers[0], "connection": connections[0]}

tab1, tab2, tab3 = st.tabs(["🔍 Check Risk", "📊 Data Insights", "📜 History"])

# =====================================================================
# TAB 1: CHECK RISK
# =====================================================================
with tab1:
    with st.container(border=True):
        st.markdown('<div class="section">📝 Customer details</div>', unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3)
        with c1:
            credit_score = st.slider("Credit score", 300, 850, start["credit"], key=preset + "c")
            annual_income = st.number_input("Annual income", 10000, 500000, start["income"], step=1000, key=preset + "i")
        with c2:
            checkout_time = st.slider("Checkout time (seconds)", 1, 180, start["checkout"], key=preset + "t")
            provider = st.selectbox("BNPL provider", providers, index=providers.index(start["provider"]), key=preset + "p")
        with c3:
            connection = st.radio("Connection type", connections, index=connections.index(start["connection"]),
                                  key=preset + "n", horizontal=True)
            st.write("")
            check = st.button("🔍 Check risk", type="primary", width="stretch")

    if check:
        score = predict_risk(credit_score, annual_income, checkout_time, provider, connection)
        st.session_state["last"] = {
            "score": score, "credit_score": credit_score, "annual_income": annual_income,
            "checkout_time": checkout_time, "provider": provider, "connection": connection}
        if score >= cutoff:
            decision = "HIGH RISK"
        elif score >= cutoff / 2:
            decision = "MEDIUM RISK"
        else:
            decision = "LOW RISK"
        st.session_state["history"].append({
            "Credit score": credit_score, "Income": annual_income, "Checkout (s)": checkout_time,
            "Provider": provider, "Connection": connection,
            "Chance of default %": round(100 * score, 1), "Result": decision})

    last = st.session_state["last"]

    if last is None:
        st.info("👆 Fill in the details above and click **Check risk**.")
    else:
        score = last["score"]
        percent = round(100 * score, 1)

        if score >= cutoff:
            css, level, icon, advice = "result-high", "HIGH RISK", "🚨", "Needs an extra check before approval."
        elif score >= cutoff / 2:
            css, level, icon, advice = "result-mid", "MEDIUM RISK", "⚠️", "Below the cut-off, but keep an eye on this customer."
        else:
            css, level, icon, advice = "result-low", "LOW RISK", "✅", "Looks like a normal customer."

        # Half-circle meter (0% to 50%+), with the cut-off marked
        frac = min(score / 0.5, 1.0)
        cut_frac = min(cutoff / 0.5, 1.0)
        nx = 110 - 72 * math.cos(math.pi * frac)
        ny = 110 - 72 * math.sin(math.pi * frac)
        tx1 = 110 - 78 * math.cos(math.pi * cut_frac)
        ty1 = 110 - 78 * math.sin(math.pi * cut_frac)
        tx2 = 110 - 102 * math.cos(math.pi * cut_frac)
        ty2 = 110 - 102 * math.sin(math.pi * cut_frac)
        gauge = (
            '<svg viewBox="0 0 220 135" style="width:100%;max-width:340px;display:block;margin:auto">'
            '<defs><linearGradient id="g" x1="0" x2="1">'
            '<stop offset="0%" stop-color="#22c55e"/><stop offset="45%" stop-color="#f59e0b"/>'
            '<stop offset="100%" stop-color="#ef4444"/></linearGradient></defs>'
            '<path d="M 20 110 A 90 90 0 0 1 200 110" fill="none" stroke="url(#g)" stroke-width="16" stroke-linecap="round"/>'
            '<line x1="' + str(round(tx1, 1)) + '" y1="' + str(round(ty1, 1)) + '" x2="' + str(round(tx2, 1)) +
            '" y2="' + str(round(ty2, 1)) + '" stroke="#6b7280" stroke-width="3"/>'
            '<line x1="110" y1="110" x2="' + str(round(nx, 1)) + '" y2="' + str(round(ny, 1)) +
            '" stroke="#6366f1" stroke-width="5" stroke-linecap="round"/>'
            '<circle cx="110" cy="110" r="8" fill="#6366f1"/>'
            '<text x="20" y="130" font-size="9" fill="gray" text-anchor="middle">0%</text>'
            '<text x="200" y="130" font-size="9" fill="gray" text-anchor="middle">50%+</text>'
            '</svg>')

        left, right = st.columns([1, 1])
        with left:
            st.markdown('<div class="result-card ' + css + '" style="text-align:center">' + gauge +
                        '<div style="font-size:2.8rem;font-weight:800;line-height:1.1">' + str(percent) + '%</div>'
                        '<div class="level">' + icon + ' ' + level + '</div>'
                        '<div class="sub">' + advice + '</div>'
                        '<div class="sub" style="font-size:0.8rem">grey line on the meter = cut-off (' + str(cutoff) + ')</div>'
                        '</div>', unsafe_allow_html=True)
        with right:
            st.markdown('<div class="section">🔎 What affects this result</div>', unsafe_allow_html=True)
            factors = []
            if last["credit_score"] < 580:
                factors.append(("⚠️", "Credit score is below 580. This is the strongest risk sign in the data."))
            else:
                factors.append(("✅", "Credit score is 580 or more. Only about 2 in 100 such customers default."))
            if last["connection"] == "VPN" and last["credit_score"] < 580:
                factors.append(("⚠️", "VPN together with a low credit score is the riskiest mix."))
            elif last["connection"] == "VPN":
                factors.append(("⚠️", "The customer uses a VPN. VPN users default more often."))
            else:
                factors.append(("✅", "No VPN used."))
            if last["checkout_time"] <= 15:
                factors.append(("⚠️", "Very fast checkout (15 seconds or less) is slightly riskier."))
            if last["provider"] == "Afterpay":
                factors.append(("⚠️", "Afterpay has a slightly higher default rate than the other providers."))
            for icon_f, text in factors:
                st.markdown('<div class="factor">' + icon_f + " " + text + "</div>", unsafe_allow_html=True)
            st.caption("Average default rate in the training data: about 8.5%.")

        # What-if: how would the chance change if one thing were different?
        st.markdown('<div class="section">🧪 What if...?</div>', unsafe_allow_html=True)
        what_if = []
        if last["credit_score"] < 580:
            what_if.append(("Credit score was 600",
                            predict_risk(600, last["annual_income"], last["checkout_time"], last["provider"], last["connection"])))
        if last["connection"] == "VPN":
            what_if.append(("No VPN (WiFi)",
                            predict_risk(last["credit_score"], last["annual_income"], last["checkout_time"], last["provider"], "WiFi")))
        if last["checkout_time"] <= 15:
            what_if.append(("Checkout took 60 seconds",
                            predict_risk(last["credit_score"], last["annual_income"], 60, last["provider"], last["connection"])))
        if last["provider"] == "Afterpay":
            what_if.append(("Provider was Affirm",
                            predict_risk(last["credit_score"], last["annual_income"], last["checkout_time"], "Affirm", last["connection"])))

        if len(what_if) == 0:
            st.success("None of the risk signs are present, so there is nothing to improve here.")
        else:
            cols = st.columns(len(what_if))
            for i in range(len(what_if)):
                new_percent = round(100 * what_if[i][1], 1)
                cols[i].metric(what_if[i][0], str(new_percent) + "%",
                               delta=str(round(new_percent - percent, 1)) + " points", delta_color="inverse")

# =====================================================================
# TAB 2: DATA INSIGHTS
# =====================================================================
with tab2:
    st.markdown('<div class="section">📊 What the training data shows</div>', unsafe_allow_html=True)
    if os.path.exists("bnpl_dataset_cleaned.csv"):
        data = pd.read_csv("bnpl_dataset_cleaned.csv")

        k1, k2, k3, k4 = st.columns(4)
        k1.markdown('<div class="kpi"><div class="v">' + format(len(data), ",") + '</div><div class="l">Purchases</div></div>', unsafe_allow_html=True)
        k2.markdown('<div class="kpi"><div class="v">' + str(round(100 * data["default_flag"].mean(), 1)) + '%</div><div class="l">Default rate</div></div>', unsafe_allow_html=True)
        k3.markdown('<div class="kpi"><div class="v">580</div><div class="l">Credit score step</div></div>', unsafe_allow_html=True)
        k4.markdown('<div class="kpi"><div class="v">' + str(cutoff) + '</div><div class="l">Model cut-off</div></div>', unsafe_allow_html=True)
        st.write("")

        a, b = st.columns(2)
        with a:
            st.markdown("**Default rate by credit score**")
            groups = pd.cut(data["credit_score"], [299, 399, 499, 579, 649, 749, 850],
                            labels=["300-399", "400-499", "500-579", "580-649", "650-749", "750-850"])
            st.bar_chart((data.groupby(groups, observed=True)["default_flag"].mean() * 100).round(1))
            st.caption("Below 580 about 14% default. From 580 only about 2%.")
        with b:
            st.markdown("**Default rate by connection type**")
            st.bar_chart((data.groupby("connection_type")["default_flag"].mean() * 100).round(1))
            st.caption("VPN customers default more often.")

        st.markdown("**Default rate by BNPL provider**")
        st.bar_chart((data.groupby("bnpl_provider")["default_flag"].mean() * 100).round(1))
    else:
        st.info("Put `bnpl_dataset_cleaned.csv` in the same folder as `app.py` to see the charts here.")

# =====================================================================
# TAB 3: HISTORY
# =====================================================================
with tab3:
    st.markdown('<div class="section">📜 Checks made in this session</div>', unsafe_allow_html=True)
    if len(st.session_state["history"]) == 0:
        st.info("No checks yet. Your checks will appear here.")
    else:
        table = pd.DataFrame(st.session_state["history"])
        st.dataframe(table, width="stretch", hide_index=True)
        h1, h2 = st.columns(2)
        h1.download_button("⬇️ Download as CSV", table.to_csv(index=False), "bnpl_checks.csv", "text/csv",
                           width="stretch")
        if h2.button("🗑️ Clear history", width="stretch"):
            st.session_state["history"] = []
            st.session_state["last"] = None
            st.rerun()

with st.expander("ℹ️ How does this work?"):
    st.write(
        "The model was trained in the notebook on past BNPL purchases. "
        "It looks at the credit score, income, checkout time, BNPL provider and connection type, "
        "and gives a chance of default. If the chance is at or above the cut-off, the customer is marked as high risk. "
        "The cut-off was chosen so that a missed default costs more than a false alarm."
    )

st.markdown('<div class="footer">Made with Streamlit · Sample data · Use it to support a human decision, not to replace it</div>',
            unsafe_allow_html=True)
