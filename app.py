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
