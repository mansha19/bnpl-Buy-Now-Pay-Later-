import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="BNPL Default Risk", page_icon="💳")

# Load the saved model (made in the notebook, Step 12)
saved = joblib.load("bnpl_model.joblib")
model = saved["model"]
scaler = saved["scaler"]
columns = saved["columns"]
cont_cols = saved["cont_cols"]
cutoff = saved["cutoff"]

# Provider and connection choices come from the model columns
providers = [c.replace("bnpl_provider_", "") for c in columns if c.startswith("bnpl_provider_")]
connections = [c.replace("connection_type_", "") for c in columns if c.startswith("connection_type_")]

st.title("💳 BNPL Default Risk Checker")
st.write("Type the customer details to see the chance of default. "
         "This is a sample-data model. It is a risk score, not a final decision.")

col1, col2 = st.columns(2)
with col1:
    credit_score = st.number_input("Credit score (300 - 850)", min_value=300, max_value=850, value=650, step=1)
    annual_income = st.number_input("Annual income", min_value=10000, max_value=500000, value=60000, step=1000)
    checkout_time = st.number_input("Checkout time (seconds)", min_value=1, max_value=600, value=60, step=1)
with col2:
    provider = st.selectbox("BNPL provider", providers)
    connection = st.selectbox("Connection type", connections)

if st.button("Check risk"):
    # One row with the same columns as the training data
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

    new[cont_cols] = scaler.transform(new[cont_cols])      # same scaling as training

    score = model.predict_proba(new)[0, 1]

    st.subheader("Result")
    st.metric("Chance of default", str(round(100 * score, 1)) + " %")
    st.progress(min(float(score) / 0.5, 1.0))

    if score >= cutoff:
        st.error("RISKY - this customer needs an extra check.")
    else:
        st.success("SAFE - normal customer.")

    st.caption("Cut-off used: " + str(cutoff) + ". About 8.5 in 100 customers default in the training data.")
