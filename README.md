# 🏦 Bank Customer Churn Prediction using Machine Learning

An end-to-end machine learning project that predicts which bank customers are likely to leave (churn), so the bank can target retention efforts at the right people. The project covers exploratory data analysis, feature engineering, encoding, model training, evaluation with cross-validation, and feature-importance analysis across three models: **Logistic Regression**, **Random Forest** and **XGBoost**.

![Python](https://img.shields.io/badge/Python-3.x-blue) ![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange) ![XGBoost](https://img.shields.io/badge/XGBoost-boosting-green) ![Status](https://img.shields.io/badge/status-complete-brightgreen)

---

## 📌 Table of Contents
1. [Problem Statement](#-problem-statement)
2. [Dataset](#-dataset)
3. [Project Workflow](#-project-workflow)
4. [Key EDA Findings](#-key-eda-findings)
5. [Feature Engineering & Preprocessing](#-feature-engineering--preprocessing)
6. [Models & Results](#-models--results)
7. [Feature Importance](#-feature-importance)
8. [Conclusions & Business Recommendation](#-conclusions--business-recommendation)
9. [Limitations & Future Work](#-limitations--future-work)
10. [Repository Structure](#-repository-structure)
11. [How to Run](#-how-to-run)
12. [Tech Stack](#-tech-stack)
13. [Author](#-author)

---

## 🎯 Problem Statement

Acquiring a new customer costs far more than keeping an existing one. If a bank can identify customers who are likely to churn *before* they leave, it can step in with targeted offers or outreach. This project builds and compares classification models that predict whether a customer will exit the bank (`Exited = 1`) based on demographic and account information.

## 📂 Dataset

- **File:** `data/Churn_Modelling.csv`
- **Size:** 10,000 customers × 14 columns (no missing values)
- **Target:** `Exited` (1 = customer left, 0 = customer stayed)
- **Class balance:** 7,963 retained (79.63%) vs 2,037 churned (20.37%), so the data is **imbalanced**

| Column | Description |
|---|---|
| `RowNumber`, `CustomerId`, `Surname` | Identifiers (dropped before modelling) |
| `CreditScore` | Customer credit score (350 to 850) |
| `Geography` | Country: France, Germany or Spain |
| `Gender` | Female / Male |
| `Age` | Age in years (18 to 92) |
| `Tenure` | Years with the bank (0 to 10) |
| `Balance` | Account balance |
| `NumOfProducts` | Number of bank products held (1 to 4) |
| `HasCrCard` | Whether the customer has a credit card (1/0) |
| `IsActiveMember` | Whether the customer is an active member (1/0) |
| `EstimatedSalary` | Estimated annual salary |
| `Exited` | **Target**: churned (1) or stayed (0) |

## 🔄 Project Workflow

```
Load data → Drop identifiers → EDA (univariate, bivariate, correlation)
   → Feature engineering → Encoding (label + one-hot)
   → Stratified 80/20 train-test split → Train 3 models
   → Evaluate (Accuracy, Precision, Recall, F1, ROC-AUC)
   → 5-fold stratified cross-validation → Feature importance → Conclusions
```

## 🔍 Key EDA Findings

Churn rates computed directly from the dataset:

| Segment | Churn rate |
|---|---|
| **Overall** | 20.4% |
| France / Spain / **Germany** | 16.2% / 16.7% / **32.4%** |
| Female / Male | 25.1% / 16.5% |
| Active / **Inactive** members | 14.3% / **26.9%** |
| 1 / 2 / 3 / 4 products | 27.7% / 7.6% / 82.7% / 100% (only 266 and 60 customers in the 3- and 4-product groups) |
| Age 18 to 30 / 31 to 40 / **41 to 50 / 51 to 60** / 60+ | 7.5% / 12.1% / **34.0% / 56.2%** / 24.8% |

Other observations:
- About **36% of customers have a zero balance**, which gives the `Balance` distribution a large spike at 0.
- `Age` has the strongest linear correlation with churn (about +0.29), followed by `IsActiveMember` (about -0.16) and `Balance` (about +0.12).
- `HasCrCard`, `Tenure` and `EstimatedSalary` show almost no relationship with churn on their own.

<p align="center">
  <img src="images/eda_age_distribution.png" width="32%" alt="Age distribution">
  <img src="images/eda_balance_distribution.png" width="32%" alt="Balance distribution">
  <img src="images/eda_creditscore_distribution.png" width="32%" alt="Credit score distribution">
</p>
<p align="center">
  <img src="images/eda_boxplots_by_churn.png" width="40%" alt="Boxplots by churn">
  <img src="images/eda_correlation_heatmap.png" width="48%" alt="Correlation heatmap">
</p>

## 🛠 Feature Engineering & Preprocessing

**New features**
- `balance_to_salary` = `Balance / EstimatedSalary`
- `tenure_by_age` = `Tenure / Age`

**Encoding**
- `Gender`: label encoded (Female = 0, Male = 1)
- `Geography`: one-hot encoded with `drop_first=True` (`Geography_Germany`, `Geography_Spain`; France is the baseline)

**Split and scaling**
- 80/20 train-test split (8,000 / 2,000) with `stratify=y` and `random_state=42`, so both sets keep the same churn ratio
- `StandardScaler` is applied inside a scikit-learn `Pipeline` for Logistic Regression only (tree-based models do not need scaling)

**Handling class imbalance**
- Logistic Regression: `class_weight="balanced"`
- XGBoost: `scale_pos_weight` ≈ 3.91 (retained ÷ churned in the training set)
- Random Forest: default settings (no class weighting)

## 🤖 Models & Results

### Test-set performance (2,000 customers, 407 actual churners)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.7130 | 0.3879 | **0.7101** | 0.5017 | 0.7754 |
| Random Forest | **0.8695** | **0.8174** | 0.4619 | 0.5903 | **0.8503** |
| XGBoost | 0.8320 | 0.5794 | 0.6364 | **0.6066** | 0.8285 |

### 5-fold stratified cross-validation (ROC-AUC, training data)

| Model | Mean | Std |
|---|---|---|
| Logistic Regression | 0.7665 | 0.0209 |
| Random Forest | **0.8497** | 0.0129 |
| XGBoost | 0.8381 | 0.0125 |

The cross-validation scores are close to the test-set scores, which suggests the results are stable and not an artefact of one lucky split.

### Confusion matrices

<p align="center">
  <img src="images/cm_logistic_regression.png" width="30%" alt="Logistic Regression confusion matrix">
  <img src="images/cm_random_forest.png" width="30%" alt="Random Forest confusion matrix">
  <img src="images/cm_xgboost.png" width="30%" alt="XGBoost confusion matrix">
</p>

## ⭐ Feature Importance

Top features by model (Logistic Regression uses absolute scaled coefficients; the tree models use built-in importances):

| Rank | Logistic Regression | Random Forest | XGBoost |
|---|---|---|---|
| 1 | Age | Age | NumOfProducts |
| 2 | IsActiveMember | NumOfProducts | IsActiveMember |
| 3 | tenure_by_age | CreditScore | Age |
| 4 | Geography_Germany | EstimatedSalary | Geography_Germany |

<p align="center">
  <img src="images/fi_logistic_regression.png" width="32%" alt="Logistic Regression feature importance">
  <img src="images/fi_random_forest.png" width="32%" alt="Random Forest feature importance">
  <img src="images/fi_xgboost.png" width="32%" alt="XGBoost feature importance">
</p>

> ⚠️ Feature importance shows what the models *use* to predict churn. It does **not** prove those features *cause* churn.

## ✅ Conclusions & Business Recommendation

- **Random Forest** has the best overall discrimination (test ROC-AUC 0.8503, CV ROC-AUC 0.8497) and the highest precision (81.7%), so customers it flags are very likely to actually churn. Its recall is only 46.2%, meaning it misses over half of the real churners.
- **XGBoost** has the best F1 (0.6066) and a much better recall (63.6%), so it catches more churners at the cost of more false alarms.
- **Logistic Regression** has the highest recall (71.0%) but very low precision (38.8%), so it flags many customers who would not have left.
- **Which model to use depends on the business cost:**
  - If *missing a churner is more costly* than contacting extra low-risk customers → **XGBoost** (or tune a threshold for higher recall).
  - If *retention offers are expensive* and need to be well targeted → **Random Forest**.
- **Consistent risk signals** across models: `Age`, `NumOfProducts`, `IsActiveMember` and `Geography` (especially Germany).

## 🚧 Limitations & Future Work

- Hyperparameters were not tuned (GridSearchCV / RandomizedSearchCV / Optuna would be a natural next step).
- Predictions use the default 0.5 probability threshold; tuning the threshold using a precision-recall curve would let the bank choose its own precision/recall trade-off.
- Class-imbalance handling differs between models; trying SMOTE or class weights for Random Forest would make the comparison fairer.
- Adding SHAP values would give per-customer explanations.
- The dataset is a single snapshot, so it cannot capture behaviour over time (transactions, complaints, app usage).
- Wrapping the best model in a small app (Streamlit / Flask) would make it usable by non-technical teams.

## 📁 Repository Structure

```text
Bank-Customer-Churn-Prediction-using-ML/
│
├── data/
│   └── Churn_Modelling.csv
│
├── docs/
│   └── Bank_Customer_Churn_Prediction_using_ML_Project_Documentation.docx
│
├── images/
│
├── Bank_Customer_Churn_Prediction_ML.ipynb
│
├── requirements.txt
│
└── README.md
```

## ▶️ How to Run

```bash
# 1. Clone the repository
git clone https://github.com/PadmanabhuniPoojaSree/Bank-Customer-Churn-Prediction-using-ML.git
cd Bank-Customer-Churn-Prediction-using-ML

# 2. (Optional) create a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Launch the notebook
jupyter notebook Bank_Customer_Churn_Prediction_ML.ipynb
```

## 🧰 Tech Stack

Python · Pandas · NumPy · Matplotlib · Seaborn · scikit-learn · XGBoost · Jupyter Notebook

## 👩‍💻 Author

**Pooja Sree Padmanabhuni**

- GitHub: [PadmanabhuniPoojaSree](https://github.com/PadmanabhuniPoojaSree)
- LinkedIn: [PoojaSreeP](https://www.linkedin.com/in/pooja-sree-p-88134624b/)