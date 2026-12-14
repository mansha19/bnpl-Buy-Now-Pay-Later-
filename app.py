import os
import math
import html
import joblib
import pandas as pd
import streamlit as st

# ============================================================
# BNPL DEFAULT RISK CHECKER | FinTech Risk Analytics Dashboard
# Keeps the original trained model + preprocessing pipeline.
# ============================================================

st.set_page_config(
    page_title="BNPL Risk Intelligence",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------- Load model artifacts ----------
@st.cache_resource
def load_artifacts():
    saved = joblib.load("bnpl_model.joblib")
    required = {"model", "scaler", "columns", "cont_cols", "cutoff", "model_name"}
    missing = required.difference(saved)
    if missing:
        raise ValueError(f"Model file is missing: {', '.join(sorted(missing))}")
    return saved

try:
    saved = load_artifacts()
except FileNotFoundError:
    st.error("Model file not found. Place `bnpl_model.joblib` beside `app.py`.")
    st.stop()
except Exception as exc:
    st.error(f"Could not load the model: {exc}")
    st.stop()

model = saved["model"]
scaler = saved["scaler"]
columns = saved["columns"]
cont_cols = saved["cont_cols"]
cutoff = float(saved["cutoff"])
model_name = str(saved["model_name"])

providers = [c.replace("bnpl_provider_", "") for c in columns
             if c.startswith("bnpl_provider_")]
connections = [c.replace("connection_type_", "") for c in columns
               if c.startswith("connection_type_")]

if not providers or not connections:
    st.error("Provider or connection categories are missing from the saved model.")
    st.stop()


# ---------- Prediction: same features and transformations as training ----------
def predict_risk(credit_score, annual_income, checkout_time, provider, connection):
    new = pd.DataFrame(0, index=[0], columns=columns)
    new["credit_score"] = credit_score
    new["annual_income"] = annual_income
    new["checkout_time_seconds"] = checkout_time
    new["low_credit_flag"] = int(credit_score < 580)
    new["is_vpn"] = int(connection == "VPN")
    new["vpn_and_low_credit"] = new["is_vpn"] * new["low_credit_flag"]
    new["fast_checkout_flag"] = int(checkout_time <= 15)

    provider_col = "bnpl_provider_" + provider
    connection_col = "connection_type_" + connection
    if provider_col not in new.columns or connection_col not in new.columns:
        raise ValueError("Selected category is not supported by the saved model.")

    new[provider_col] = 1
    new[connection_col] = 1
    new[cont_cols] = scaler.transform(new[cont_cols])
    return float(model.predict_proba(new)[0, 1])


def risk_band(score):
    if score >= cutoff:
        return "HIGH RISK", "🔴", "high", "Requires additional review"
    if score >= cutoff / 2:
        return "MEDIUM RISK", "🟠", "medium", "Review the customer carefully"
    return "LOW RISK", "🟢", "low", "Lower predicted default risk"


def money(value):
    return f"₹{value:,.0f}"


# ---------- Session state ----------
if "history" not in st.session_state:
    st.session_state.history = []
if "last" not in st.session_state:
    st.session_state.last = None

# ---------- Visual design ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');

:root {
  --ink: #17243b;
  --muted: #718096;
  --line: rgba(125, 145, 170, .22);
  --blue: #4776e6;
  --teal: #18a999;
}
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.stApp { background: #f4f7fb; }
.block-container { max-width: 1420px; padding-top: 1.6rem; padding-bottom: 3rem; }
[data-testid="stSidebar"] { background: #101d35; }
[data-testid="stSidebar"] * { color: #e8eef9 !important; }
[data-testid="stSidebar"] [data-testid="stRadio"] label { color: #e8eef9 !important; }
[data-testid="stSidebar"] hr { border-color: rgba(255,255,255,.15); }

.hero {
  position: relative; overflow: hidden; padding: 30px 34px; border-radius: 22px;
  color: white; margin-bottom: 22px;
  background: linear-gradient(115deg, #142744 0%, #244a78 52%, #347c91 100%);
  box-shadow: 0 14px 34px rgba(24, 49, 82, .16);
}
.hero:after {
  content: ""; position: absolute; width: 280px; height: 280px; border-radius: 50%;
  right: 5%; top: -150px; border: 1px solid rgba(255,255,255,.16);
  box-shadow: 0 0 0 30px rgba(255,255,255,.035), 0 0 0 65px rgba(255,255,255,.025);
}
.hero-kicker { text-transform: uppercase; letter-spacing: 2px; font-size: .72rem;
  font-weight: 700; color: #9fe7df; margin-bottom: 8px; }
.hero h1 { font-family: 'Manrope', sans-serif; color: white; font-size: 2.05rem;
  line-height: 1.2; margin: 0; font-weight: 800; }
.hero p { color: #d8e5f3; margin: 9px 0 0; font-size: 1rem; max-width: 720px; }
.hero-meta { display: flex; flex-wrap: wrap; gap: 9px; margin-top: 18px; }
.hero-pill { background: rgba(255,255,255,.12); border: 1px solid rgba(255,255,255,.15);
  border-radius: 30px; padding: 6px 12px; font-size: .78rem; color: #f4f8ff; }

.section-title { font-family: 'Manrope', sans-serif; font-size: 1.12rem;
  font-weight: 800; color: var(--ink); margin: 8px 0 4px; }
.section-subtitle { color: var(--muted); font-size: .88rem; margin-bottom: 14px; }
div[data-testid="stVerticalBlockBorderWrapper"] {
  border-color: var(--line) !important; border-radius: 17px !important;
  background: rgba(255,255,255,.88);
}
div[data-testid="stMetric"] {
  background: white; border: 1px solid var(--line); border-radius: 15px;
  padding: 15px 17px; box-shadow: 0 5px 18px rgba(30,55,90,.035);
}
div[data-testid="stMetricLabel"] { color: #718096; font-size: .8rem; }
div[data-testid="stMetricValue"] { color: #17243b; font-family: 'Manrope',sans-serif; }
.stButton > button[kind="primary"] {
  background: linear-gradient(100deg, #3569d4, #18a999); border: 0; color: white;
  border-radius: 11px; font-weight: 700; min-height: 46px;
  box-shadow: 0 7px 16px rgba(53,105,212,.18);
}
.stButton > button { border-radius: 10px; }
.stTabs [data-baseweb="tab-list"] { gap: 8px; border-bottom: 1px solid var(--line); }
.stTabs [data-baseweb="tab"] { border-radius: 10px 10px 0 0; padding: 12px 18px; }
.stProgress > div > div > div > div { background: linear-gradient(90deg,#18a999,#4776e6); }
.risk-panel { border-radius: 18px; padding: 24px; text-align: center;
  background: white; border: 1px solid var(--line); box-shadow: 0 8px 24px rgba(30,55,90,.05); }
.risk-panel.low { border-top: 5px solid #18a66a; }
.risk-panel.medium { border-top: 5px solid #e7a52d; }
.risk-panel.high { border-top: 5px solid #e05252; }
.risk-score { font-family: 'Manrope',sans-serif; font-size: 3.25rem;
  line-height: 1.15; font-weight: 800; color: #17243b; margin: 8px 0; }
.risk-label { font-family: 'Manrope',sans-serif; font-size: 1.12rem;
  font-weight: 800; color: #17243b; }
.risk-note { color: #718096; font-size: .86rem; margin-top: 5px; }
.factor { background: white; border: 1px solid var(--line); border-radius: 12px;
  padding: 12px 14px; margin: 8px 0; color: #33445d; font-size: .9rem; }
.small-note { color: #718096; font-size: .78rem; }
.footer { text-align: center; color: #8a98aa; font-size: .8rem; margin-top: 36px; }
div[data-testid="stAlert"] { border-radius: 12px; }
@media (max-width: 700px) {
  .hero { padding: 23px 20px; }
  .hero h1 { font-size: 1.55rem; }
  .block-container { padding-left: 1rem; padding-right: 1rem; }
}
</style>
""", unsafe_allow_html=True)

# ---------- Sidebar ----------
with st.sidebar:
    st.markdown("## 💳 BNPL Intelligence")
    st.caption("RISK ANALYTICS WORKSPACE")
    st.divider()
    st.markdown("**Quick customer profiles**")
    preset = st.radio(
        "Choose a starting profile",
        ["Custom customer", "Lower-risk example", "Higher-risk example"],
        index=0,
        label_visibility="collapsed",
    )
    st.caption("Profiles only prefill the inputs. Run the model to calculate a score.")
    st.divider()
    st.markdown("**Risk bands**")
    st.markdown(
        f"🟢 **Low** · below {cutoff / 2:.3f}\n\n"
        f"🟠 **Medium** · {cutoff / 2:.3f} to {cutoff:.3f}\n\n"
        f"🔴 **High** · {cutoff:.3f} or above"
    )
    st.divider()
    st.markdown("**Model information**")
    st.caption(f"Model: {model_name}")
    st.caption(f"Decision cut-off: {cutoff:.3f}")
    st.caption("Trained using sample / synthetic data.")
    st.warning("A model score is a decision-support signal, not an approval or rejection decision.")

# ---------- Header ----------
st.markdown(
    f"""
    <div class="hero">
      <div class="hero-kicker">Buy Now, Pay Later · Risk intelligence</div>
      <h1>Customer Default Risk Dashboard</h1>
      <p>Evaluate a customer's predicted probability of missing a BNPL payment,
      explore the factors behind the score, and compare alternative scenarios.</p>
      <div class="hero-meta">
        <span class="hero-pill">🤖 {html.escape(model_name)}</span>
        <span class="hero-pill">🎯 Cut-off: {cutoff:.3f}</span>
        <span class="hero-pill">🧪 Sample-data model</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------- Profile defaults ----------
if preset == "Lower-risk example":
    defaults = {"credit": 720, "income": 85000, "checkout": 75,
                "provider": "Affirm", "connection": "WiFi"}
elif preset == "Higher-risk example":
    defaults = {"credit": 520, "income": 32000, "checkout": 10,
                "provider": "Afterpay", "connection": "VPN"}
else:
    defaults = {"credit": 650, "income": 60000, "checkout": 60,
                "provider": providers[0], "connection": connections[0]}

# Use stable widget keys so changing the preset does not create confusing stale widgets.
def set_profile():
    if preset == "Lower-risk example":
        values = {"credit": 720, "income": 85000, "checkout": 75,
                  "provider": "Affirm", "connection": "WiFi"}
    elif preset == "Higher-risk example":
        values = {"credit": 520, "income": 32000, "checkout": 10,
                  "provider": "Afterpay", "connection": "VPN"}
    else:
        values = {"credit": 650, "income": 60000, "checkout": 60,
                  "provider": providers[0], "connection": connections[0]}
    st.session_state["credit_input"] = values["credit"]
    st.session_state["income_input"] = values["income"]
    st.session_state["checkout_input"] = values["checkout"]
    st.session_state["provider_input"] = values["provider"] if values["provider"] in providers else providers[0]
    st.session_state["connection_input"] = values["connection"] if values["connection"] in connections else connections[0]

if "profile_loaded" not in st.session_state:
    st.session_state.profile_loaded = "Custom customer"
if st.session_state.profile_loaded != preset:
    set_profile()
    st.session_state.profile_loaded = preset

for key, value in {
    "credit_input": defaults["credit"],
    "income_input": defaults["income"],
    "checkout_input": defaults["checkout"],
    "provider_input": defaults["provider"] if defaults["provider"] in providers else providers[0],
    "connection_input": defaults["connection"] if defaults["connection"] in connections else connections[0],
}.items():
    if key not in st.session_state:
        st.session_state[key] = value

tab_check, tab_insights, tab_history = st.tabs(
    ["🔎  Risk assessment", "📈  Portfolio insights", "🕘  Assessment history"]
)

# ============================================================
# TAB 1 — RISK ASSESSMENT
# ============================================================
with tab_check:
    st.markdown('<div class="section-title">Customer profile</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-subtitle">Enter the purchase and customer details to generate a model-based risk estimate.</div>',
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        left, middle, right = st.columns(3, gap="large")
        with left:
            st.markdown("**01 · Credit profile**")
            credit_score = st.slider("Credit score", 300, 850, key="credit_input",
                                     help="Credit score used by this model.")
            annual_income = st.number_input(
                "Annual income (₹)", min_value=10000, max_value=500000,
                step=1000, key="income_input", format="%d",
            )
        with middle:
            st.markdown("**02 · Checkout behaviour**")
            checkout_time = st.slider(
                "Checkout completion time", 1, 180, key="checkout_input",
                help="Time taken to complete checkout, in seconds.",
            )
            provider = st.selectbox("BNPL provider", providers, key="provider_input")
        with right:
            st.markdown("**03 · Connection details**")
            connection = st.radio(
                "Connection type", connections, key="connection_input",
                horizontal=True,
            )
            st.caption("The model also derives low-credit, VPN interaction, and fast-checkout features.")

        st.divider()
        run_col, helper_col = st.columns([1, 2], vertical_alignment="center")
        with run_col:
            run_check = st.button("⚡  Analyse customer risk", type="primary",
                                  use_container_width=True)
        with helper_col:
            st.caption("The original saved model and scaler are used. No model is retrained in this app.")

    if run_check:
        try:
            score = predict_risk(credit_score, annual_income, checkout_time, provider, connection)
            decision, icon, band, advice = risk_band(score)
            result = {
                "score": score,
                "credit_score": credit_score,
                "annual_income": annual_income,
                "checkout_time": checkout_time,
                "provider": provider,
                "connection": connection,
                "decision": decision,
            }
            st.session_state.last = result
            st.session_state.history.append({
                "Credit score": credit_score,
                "Annual income (₹)": annual_income,
                "Checkout (sec)": checkout_time,
                "Provider": provider,
                "Connection": connection,
                "Default probability (%)": round(score * 100, 1),
                "Risk level": decision,
            })
        except Exception as exc:
            st.error(f"Prediction could not be completed: {exc}")

    last = st.session_state.last
    if last is None:
        st.markdown("")
        st.info("Your assessment will appear here after you select a customer profile and click **Analyse customer risk**.")
    else:
        score = last["score"]
        percent = score * 100
        decision, icon, band, advice = risk_band(score)

        st.markdown('<div class="section-title">Assessment result</div>', unsafe_allow_html=True)
        st.markdown(
            f"""
            <div class="risk-panel {band}">
              <div class="small-note">PREDICTED PROBABILITY OF DEFAULT</div>
              <div class="risk-score">{percent:.1f}%</div>
              <div class="risk-label">{icon} {decision}</div>
              <div class="risk-note">{advice}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.progress(min(max(score, 0.0), 1.0), text=f"Probability scale · {percent:.1f}%")
        st.caption(f"Model cut-off: {cutoff:.3f} ({cutoff * 100:.1f}%). The gauge represents model probability, not certainty.")

        st.markdown('<div class="section-title">Customer snapshot</div>', unsafe_allow_html=True)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Credit score", f'{last["credit_score"]}')
        m2.metric("Annual income", money(last["annual_income"]))
        m3.metric("Checkout time", f'{last["checkout_time"]} sec')
        m4.metric("BNPL provider", last["provider"])

        st.markdown('<div class="section-title">What may be influencing the score?</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="section-subtitle">Rule-based explanations of input patterns used by this app. These are not SHAP values or causal explanations.</div>',
            unsafe_allow_html=True,
        )
        factors = []
        if last["credit_score"] < 580:
            factors.append(("⚠️", "Credit score is below 580. The sample dataset associates this range with a higher default rate."))
        else:
            factors.append(("✓", "Credit score is 580 or above. The sample dataset shows a lower default rate in this range."))
        if last["connection"] == "VPN" and last["credit_score"] < 580:
            factors.append(("⚠️", "VPN connection combined with a low credit score is a higher-risk pattern in the sample data."))
        elif last["connection"] == "VPN":
            factors.append(("⚠️", "A VPN connection is associated with a higher default rate in the sample data."))
        else:
            factors.append(("✓", "No VPN connection is detected for this assessment."))
        if last["checkout_time"] <= 15:
            factors.append(("⚠️", "Checkout took 15 seconds or less, which the model represents as fast checkout."))
        else:
            factors.append(("✓", "Checkout time is above the fast-checkout threshold."))
        if last["provider"] == "Afterpay":
            factors.append(("⚠️", "The sample data shows a somewhat higher default rate for this provider."))
        for symbol, message in factors:
            st.markdown(f'<div class="factor">{symbol} &nbsp; {html.escape(message)}</div>', unsafe_allow_html=True)

        # What-if comparisons
        st.markdown('<div class="section-title">Scenario lab · What if?</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="section-subtitle">Change one input at a time to compare model outputs. These are hypothetical scenarios, not recommendations to alter customer data.</div>',
            unsafe_allow_html=True,
        )
        scenarios = []
        if last["credit_score"] < 580:
            scenarios.append(("Credit score set to 600", predict_risk(
                600, last["annual_income"], last["checkout_time"], last["provider"], last["connection"])))
        if last["connection"] == "VPN" and "WiFi" in connections:
            scenarios.append(("Connection changed to WiFi", predict_risk(
                last["credit_score"], last["annual_income"], last["checkout_time"], last["provider"], "WiFi")))
        if last["checkout_time"] <= 15:
            scenarios.append(("Checkout time set to 60 sec", predict_risk(
                last["credit_score"], last["annual_income"], 60, last["provider"], last["connection"])))
        if last["provider"] == "Afterpay" and "Affirm" in providers:
            scenarios.append(("Provider changed to Affirm", predict_risk(
                last["credit_score"], last["annual_income"], last["checkout_time"], "Affirm", last["connection"])))

        if scenarios:
            scenario_cols = st.columns(len(scenarios))
            for col, (label, scenario_score) in zip(scenario_cols, scenarios):
                delta = (scenario_score - score) * 100
                col.metric(label, f"{scenario_score * 100:.1f}%",
                           delta=f"{delta:+.1f} percentage points",
                           delta_color="inverse")
        else:
            st.success("No configured what-if scenarios apply to this customer profile.")

# ============================================================
# TAB 2 — PORTFOLIO INSIGHTS
# ============================================================
with tab_insights:
    st.markdown('<div class="section-title">Portfolio overview</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-subtitle">Explore patterns in the cleaned training dataset used for this project.</div>',
        unsafe_allow_html=True,
    )
    if os.path.exists("bnpl_dataset_cleaned.csv"):
        try:
            data = pd.read_csv("bnpl_dataset_cleaned.csv")
            needed = {"default_flag", "credit_score", "connection_type", "bnpl_provider"}
            missing = needed.difference(data.columns)
            if missing:
                st.warning("Dataset is missing required columns: " + ", ".join(sorted(missing)))
            else:
                k1, k2, k3, k4 = st.columns(4)
                k1.metric("Total purchases", f"{len(data):,}")
                k2.metric("Overall default rate", f'{data["default_flag"].mean() * 100:.1f}%')
                k3.metric("Credit score threshold", "580")
                k4.metric("Model cut-off", f"{cutoff:.3f}")

                st.markdown("")
                chart_left, chart_right = st.columns(2, gap="large")
                with chart_left:
                    with st.container(border=True):
                        st.markdown("**Default rate by credit score**")
                        bins = pd.cut(
                            data["credit_score"],
                            [299, 399, 499, 579, 649, 749, 850],
                            labels=["300–399", "400–499", "500–579",
                                    "580–649", "650–749", "750–850"],
                        )
                        credit_rates = (data.groupby(bins, observed=True)["default_flag"].mean() * 100).round(1)
                        st.bar_chart(credit_rates, y_label="Default rate (%)")
                        st.caption("Compare default rates across credit-score bands.")
                with chart_right:
                    with st.container(border=True):
                        st.markdown("**Default rate by connection type**")
                        connection_rates = (data.groupby("connection_type")["default_flag"].mean() * 100).round(1)
                        st.bar_chart(connection_rates, y_label="Default rate (%)")
                        st.caption("Compare observed default rates by connection category.")

                with st.container(border=True):
                    st.markdown("**Default rate by BNPL provider**")
                    provider_rates = (data.groupby("bnpl_provider")["default_flag"].mean() * 100).round(1)
                    st.bar_chart(provider_rates, y_label="Default rate (%)")
                    st.caption("These are descriptive rates in the supplied dataset, not proof that a provider causes default.")
        except Exception as exc:
            st.error(f"Could not read the dataset: {exc}")
    else:
        st.info("Add `bnpl_dataset_cleaned.csv` beside `app.py` to display portfolio charts.")

# ============================================================
# TAB 3 — ASSESSMENT HISTORY
# ============================================================
with tab_history:
    st.markdown('<div class="section-title">Assessment history</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-subtitle">Checks performed during this app session. History is cleared when the session resets.</div>',
        unsafe_allow_html=True,
    )
    if not st.session_state.history:
        st.info("No assessments yet. Run a customer risk assessment to populate this table.")
    else:
        history_df = pd.DataFrame(st.session_state.history)
        total = len(history_df)
        high_count = int((history_df["Risk level"] == "HIGH RISK").sum())
        avg_score = history_df["Default probability (%)"].mean()
        h1, h2, h3 = st.columns(3)
        h1.metric("Assessments", total)
        h2.metric("High-risk flags", high_count)
        h3.metric("Average predicted probability", f"{avg_score:.1f}%")

        with st.container(border=True):
            st.dataframe(history_df, use_container_width=True, hide_index=True)
        download_col, clear_col = st.columns(2)
        download_col.download_button(
            "⬇️  Export assessment history",
            data=history_df.to_csv(index=False).encode("utf-8"),
            file_name="bnpl_assessment_history.csv",
            mime="text/csv",
            use_container_width=True,
        )
        if clear_col.button("🗑️  Clear session history", use_container_width=True):
            st.session_state.history = []
            st.session_state.last = None
            st.rerun()

# ---------- Methodology / disclaimer ----------
with st.expander("ℹ️  How this risk checker works"):
    st.write(
        "The model was trained in a separate notebook using historical or synthetic BNPL purchase records. "
        "This app takes credit score, annual income, checkout time, BNPL provider, and connection type; "
        "creates the same engineered features; applies the saved scaler; and asks the saved classifier "
        "for a default probability. The probability is compared with the configured cut-off to display "
        "a risk band. The what-if section changes one input at a time and reruns the same model."
    )
    st.warning(
        "Project limitation: if the model was trained on computer-generated sample data, its results "
        "may not generalize to real customers. Do not use this prototype as the sole basis for lending, "
        "credit eligibility, pricing, or adverse customer decisions."
    )

st.markdown(
    '<div class="footer">BNPL Risk Intelligence · Built with Streamlit & Machine Learning · '
    'Decision support only — human review required</div>',
    unsafe_allow_html=True,
)
