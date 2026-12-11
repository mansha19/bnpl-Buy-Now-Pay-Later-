# 💳 BNPL Payment Default Prediction

A machine learning project that predicts whether a **Buy Now Pay Later (BNPL)** customer is likely to **default** (not pay back), using purchase and customer details.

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
BNPL_PROJECT/
├── PML_BNPL_Project_1.ipynb    # Main notebook (all steps, code and conclusions)
├── bnpl_dataset_v2.csv         # Clean dataset (50,000 rows, 13 columns)
├── bnpl_dataset_v2_dirty.csv   # Dirty version used to practise data cleaning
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

**Class balance:** about 76.8% paid on time, 14.7% paid late, **8.5% defaulted**, so the data is heavily imbalanced.

---

## 🔄 Workflow

1. **Understand the problem** – define the target and the goal.
2. **Collect the data** – load the dataset.
3. **Data cleaning** – fix text formats, remove `$` and `,`, convert to numbers, turn impossible values (e.g. age 150) into `NaN`, drop rows with no target.
4. **Exploratory Data Analysis** – histograms, boxplots, default rate by category, correlation heatmap, chi-square tests.
5. **Data checks** – missing values, duplicates, outliers (IQR).
6. **Feature engineering** – new features:
   - `purchase_to_income_ratio`
   - `is_vpn`
   - `low_credit_flag` (credit score below 580)
7. **Train/test split** – 80/20, stratified.
8. **Feature selection** – correlation and F-test.
9. **Preprocessing (fit on training data only)** – median imputation, outlier capping, standard scaling, one-hot encoding.
10. **Model training** – 5-fold stratified cross-validation.
11. **Hyperparameter tuning** – `GridSearchCV` scored on PR-AUC.
12. **Final evaluation** – metrics, confusion matrix, threshold analysis, permutation importance.

---

## 🤖 Models Compared

| Model | Notes |
|---|---|
| Logistic Regression | Simple and easy to explain |
| Random Forest | Many decision trees combined |
| Gradient Boosting (`HistGradientBoostingClassifier`) | Trees built one after another to fix earlier mistakes |

All models use `class_weight="balanced"` to handle the small number of defaults.

---

## 🏆 Results

**Final model:** Tuned Random Forest (`max_depth = 10`, `min_samples_leaf = 10`), chosen for the best cross-validation PR-AUC.

| Metric | Score |
|---|---:|
| Accuracy | 60.1% |
| Recall | 79.2% |
| Precision | 15.0% |
| F1 | 0.252 |
| ROC-AUC | 0.761 |
| PR-AUC | 0.260 |

**Why accuracy is low:** a dummy model that says "no default" for everyone gets about 91.5% accuracy but catches **zero** defaults. The final model trades accuracy for **recall**, so it catches about 79% of real defaults.

### Key findings
- Higher **credit score** means fewer defaults.
- **VPN users** default more than WiFi or mobile-data users.
- **BNPL provider** also appears to matter.
- Gender, browser, device type and purchase category show weak links with default.
- The three models score very close to each other. Logistic Regression is a good choice when explainability matters.

---

## ⚠️ Limitations

- Data is synthetic, not real customer data.
- Signals in the data are weak, so predictions are not always correct.
- Fairness across groups was not fully checked.
- The number of default cases in the test set is limited.
- A small tuning grid was used to save time.
- Model output should support a human decision, not replace it.

## 🚀 Future Improvements

- Use real payment history data
- Try a larger hyperparameter search
- Run a fairness check across groups
- Remove repeated or overlapping features
- Pick a cut-off threshold based on the business cost of a missed default

---

## 🛠️ Tech Stack

Python · Pandas · NumPy · Matplotlib · Seaborn · SciPy · Scikit-learn · Jupyter Notebook

## ▶️ How to Run

```bash
# 1. Clone the repository
git clone https://github.com/mansha19/<your-repo-name>.git
cd <your-repo-name>

# 2. Install the libraries
pip install pandas numpy matplotlib seaborn scipy scikit-learn jupyter

# 3. Open the notebook
jupyter notebook PML_BNPL_Project_1.ipynb
```

Keep the CSV files in the same folder as the notebook.

> Note: the notebook currently loads `bnpl_dataset_v2_dirty.csv` and cleans it in Step 3.5. The final results above were produced on the clean `bnpl_dataset_v2.csv`.

---

## Contibution

- Astha Pitambarwale(https://github.com/AsthaPitambarwale)
- Mansha Manglani(https://github.com/mansha19)
- Vivek Sanap(https://github.com/viveksanap04)
