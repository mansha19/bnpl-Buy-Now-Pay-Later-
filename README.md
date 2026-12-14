# 💳 BNPL Payment Default Prediction

A machine learning project that predicts whether a **Buy Now Pay Later (BNPL)** customer is likely to **default** (not pay back), using purchase and customer details.

🔗 **Live app:** [Open BNPL Risk Desk](https://bnpl-buy-now-pay-later.streamlit.app/)

> ⚠️ The dataset is computer-generated sample data, not real customer data. Predictions are only risk scores, not final decisions.

---

## 📌 Problem Statement

BNPL lets a customer buy something now and pay later in small parts. Sometimes the customer never pays back. This is called a **default**.

The goal is to build a model that looks at the details of a purchase and estimates the chance of default.

- **Problem type:** Binary classification
  - `1` = Defaulted
  - `0` = Did not default (`Paid On Time` or `Late Payment`)

---

## 📂 Project Structure

```
├── PML_BNPL_Project_1.ipynb    # Main notebook (all steps, code and conclusion)
├── bnpl_dataset_v2_dirty.csv   # Original dirty dataset (50,500 rows, 13 columns) - the notebook reads this
├── bnpl_dataset_cleaned.csv    # Clean data saved by the notebook (49,000 rows)
├── bnpl_model.joblib           # Saved final model (made by the notebook, Step 12)
├── app.py                      # Streamlit app (BNPL Risk Desk) that uses the saved model
├── bnpl_history.csv            # Saved assessment history (created automatically by the app)
├── config.toml                 # Streamlit theme settings
├── requirements.txt            # Libraries to install
└── README.md
```

---

## 📊 Dataset

| Column | Type | Meaning |
|---|---|---|
| `Transaction_ID` | ID | Unique purchase ID (removed before modelling) |
| `Customer_Age` | Number | Age of the customer |
| `Gender` | Category | Not used for prediction |
| `Annual_Income` | Number | Yearly income |
| `Credit_Score` | Number | Credit history score (300–850) |
| `Purchase_Category` | Category | Type of product bought |
| `BNPL_Provider` | Category | BNPL company or app |
| `Purchase_Amount` | Number | Cost of the purchase |
| `Device_Type` | Category | Mobile, computer or tablet |
| `Connection_Type` | Category | WiFi, 4G/5G or VPN |
| `Checkout_Time_Seconds` | Number | Time taken to complete checkout |
| `Browser` | Category | Browser used |
| `Repayment_Status` | **Target** | `Paid On Time`, `Late Payment` or `Defaulted` |

**Class balance:** only about **8.5%** of customers default, so the data is imbalanced and accuracy alone is not a good score.

---

## 🔄 Workflow

1. **Understand the problem and collect the data.**
2. **Clean the data** – fix text, remove `$` and `,`, give every number column a valid range (age 18–100, credit score 300–850, income, purchase amount and checkout time limits). Wrong values such as age 999, credit score 9999, income 1,500,000 and purchase 99,999 become empty and are filled with the training median. Remove rows with no target and repeated transactions (49,000 rows left).
3. **EDA** – only the useful graphs: default rate by credit score, by connection type, and chi-square tests.
4. **Feature engineering:**
   - `low_credit_flag` – credit score below 580
   - `is_vpn` – customer uses VPN
   - `vpn_and_low_credit` – VPN and low credit score together
   - `fast_checkout_flag` – checkout in 15 seconds or less
5. **Train/test split** – 80/20, stratified. Empty values are filled and numbers scaled using training data only.
6. **Compare models** with 5-fold cross-validation, including a **Dummy model** as the minimum score.
7. **Tune** the models with `GridSearchCV` (scored on PR-AUC).
8. **Choose the cut-off score** from training data using a cost idea (missed default = 5, false alarm = 1).
9. **Final test** – metrics, confusion matrix, ROC and PR curves, risk bands, important columns.
10. **Predictions** – one test customer and one new customer typed by the user.
11. **Save the model** – `bnpl_model.joblib` holds the model, scaler, median values, column names and cut-off.
12. **Streamlit app** – `app.py` loads the saved model and checks the risk of a new customer.

Only these columns are used by the model: `credit_score`, `annual_income`, `checkout_time_seconds`, the 4 new features, `bnpl_provider` and `connection_type`. Gender, browser, device type, purchase category, age and purchase amount showed no useful link with default.

---

## 🤖 Models Compared

| Model | CV ROC-AUC | CV PR-AUC |
|---|---:|---:|
| Dummy (always "no default") | 0.500 | 0.085 |
| Logistic Regression | 0.749 | 0.246 |
| Random Forest | 0.754 | 0.250 |
| Gradient Boosting | 0.755 | 0.250 |

All three real models are far better than the Dummy model and close to each other. After tuning, **Gradient Boosting** had the best score and was chosen.

---

## 🏆 Results (test data, cut-off 0.16)

| Metric | Score |
|---|---:|
| ROC-AUC | 0.752 |
| PR-AUC | 0.236 (Dummy = 0.085) |
| Recall | 0.325 |
| Precision | 0.345 |
| F1 | 0.335 |
| Accuracy | 0.891 |

The cut-off 0.16 was found from training data. With the normal cut-off 0.5, the model finds almost no defaults, so choosing the cut-off matters.

**Risk bands:** the very high risk group has about a 20% default rate and holds about 48% of all defaults. The top 40% of customers hold about 72% of all defaults.

### Key findings
- **Credit score below 580** gives about 14% defaults. From 580 and above only about 2%. It is a sharp step, not a smooth slope.
- **VPN users** default more. VPN with credit score below 580 is the riskiest group (about 40%).
- Afterpay and very fast checkouts are slightly riskier.
- Only a few columns carry real information, so all models stop at ROC-AUC of about 0.75.

---

## ⚠️ Limitations

- Data is synthetic, not real customer data.
- Signals in the data are weak, so predictions are not always correct.
- The cost numbers (5 and 1) are an assumption. A real company must use its own costs.
- VPN use may not be a fair reason to refuse a customer. Fairness across groups was not fully checked.
- The test set has only 830 defaults, so scores can change a little with another split.
- Model output should support a human decision, not replace it.

## 🚀 Future Improvements

- Use real payment history data (earlier late payments, earlier BNPL loans)
- Use the real cost of a default for each purchase
- Run a fairness check across groups
- Check the model again every few months with new data

---

## 🛠️ Tech Stack

Python · Pandas · NumPy · Matplotlib · SciPy · Scikit-learn · Joblib · Streamlit · Jupyter Notebook

## ▶️ How to Run

```bash
# 1. Clone the repository
git clone https://github.com/mansha19/bnpl-Buy-Now-Pay-Later-.git
cd bnpl-Buy-Now-Pay-Later-

# 2. Install the libraries
pip install -r requirements.txt

# 3. Open the notebook (it trains the model and saves bnpl_model.joblib)
jupyter notebook PML_BNPL_Project_1.ipynb

# 4. Start the web app
streamlit run app.py
```

Keep the CSV files in the same folder as the notebook. The notebook reads `bnpl_dataset_v2_dirty.csv`, cleans it, and saves `bnpl_dataset_cleaned.csv` and `bnpl_model.joblib`.

## 🖥️ Streamlit App (BNPL Risk Desk)

You can use the online version through the live app link at the top, or run it on your computer once `bnpl_model.joblib` exists:

```bash
streamlit run app.py
```

The app has 3 pages, chosen from the sidebar:

| Page | What it does |
|---|---|
| 🔍 **Assess customer** | Set the customer profile (credit score, income, checkout time, BNPL provider, connection type) or load a ready example (Safe or Risky customer). See the chance of default on a meter with the decision cut-off, the reasons behind the result, and a "What if...?" comparison that changes one input at a time. Select **Save to history** to keep the check. |
| 📊 **Portfolio insights** | Charts from `bnpl_dataset_cleaned.csv`: four summary cards (purchases, default rate, average credit score, scores below 580), then two rows of paired cards: *default rate by credit score* with *credit score and connection together* (heatmap), and *by BNPL provider* with *by connection type*. A last chart shows default rate by checkout speed. |
| 🕘 **History** | All saved checks in one full-width table (no sideways scrolling), with a *Rows to show* option (latest 10, latest 25 or all), a **Result mix** card (low, medium and high risk counts) and a **Download history (CSV)** button. |

### 💾 Permanent history

Saved checks are written to `bnpl_history.csv` in the same folder as `app.py`, so they are still there after you close Streamlit and open it again. Each row stores: saved time, credit score, income, checkout time, provider, connection type, chance of default % and the result. The file is created the first time you select **Save to history**. To start fresh, delete `bnpl_history.csv`.

> On Streamlit Community Cloud the disk is reset when the app restarts or is redeployed, so download the CSV regularly there. For a long-term online history, connect a database (for example SQLite, Supabase or Google Sheets).

Keep `bnpl_dataset_cleaned.csv` in the same folder to see the Portfolio insights charts.

> If you train the model again with a different scikit-learn version, run the notebook again so the saved model matches your version.

---

## Contribution

- [Astha Pitambarwale](https://github.com/AsthaPitambarwale)
- [Mansha Manglani](https://github.com/mansha19)
- [Vivek Sanap](https://github.com/viveksanap04)
