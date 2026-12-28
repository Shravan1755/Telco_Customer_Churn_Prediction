# Project 2 Finalization: Telco Customer Churn Prediction
**Phase 3 Capstone Deliverable (Days 31–45) | Data Science Internship Program**  
**Author:** Shravan Suhas Choudhari  
**Dataset:** `Telco_Customer_Churn.xlsx` → `cleaned_telco_customer_churn.csv` (`7,043` records, `21` original columns, `26.54%` churn rate)  
**Core Stack:** Python, Pandas, NumPy, SciPy, Matplotlib, Seaborn, Scikit-learn, Joblib, GitHub

---

## 1. Repository Organization & File Hierarchy

Organize all Project 2 notebooks, scripts, datasets, serialized models, and documentation into the following reproducible structure:

```text
Telco-Customer-Churn-Prediction/
├── data/
│   ├── raw/
│   │   └── Telco_Customer_Churn.xlsx
│   ├── processed/
│   │   ├── cleaned_telco_customer_churn.csv
│   │   ├── featured_telco_customer_churn.csv
│   │   ├── train_processed_churn.csv
│   │   └── test_processed_churn.csv
│   └── logs/
│       └── day33_preprocessing_log.json
├── notebooks/
│   ├── 01_day32_dataset_profiling.ipynb
│   ├── 02_day34_eda_churn.ipynb
│   ├── 03_day35_stats_and_leakage.ipynb
│   ├── 04_day36_feature_engineering.ipynb
│   ├── 05_day38_baseline_model.ipynb
│   ├── 06_day39_decision_tree.ipynb
│   ├── 07_day40_random_forest.ipynb
│   ├── 08_day41_evaluation_and_threshold.ipynb
│   ├── 09_day42_cv_tuning.ipynb
│   └── 10_day43_feature_importance_and_errors.ipynb
├── src/
│   ├── day33_clean_and_validate.py
│   ├── day36_feature_engineering.py
│   ├── day37_preprocessing_pipeline.py
│   └── day42_cv_tuning.py
├── models/
│   ├── day37_churn_preprocessor.joblib
│   └── day42_tuned_rf_model.joblib
├── reports/
│   ├── figures/
│   │   ├── day34_churn_eda_dashboard.png
│   │   ├── day38_baseline_model_evaluation.png
│   │   ├── day39_decision_tree_evaluation.png
│   │   ├── day40_random_forest_evaluation.png
│   │   ├── day41_evaluation_and_threshold.png
│   │   ├── day42_cv_tuning_results.png
│   │   └── day43_feature_importance_and_errors.png
│   ├── Project2_Churn_Capstone_Report.pdf
│   └── Project2_Churn_Presentation_Deck.pdf
├── requirements.txt
└── README.md
```

---

## 2. Final Capstone Report (≤ 10 Pages Content Blueprint)

### Page 1 — Executive Summary & Problem Definition
* **Business Objective:** Identify customers at risk of leaving before cancellation occurs so CRM and retention teams can intervene proactively rather than reacting after recurring revenue is lost.
* **Target Variable:** Binary `Churn` (`1` = Churned, `1,869` customers, **26.54%**; `0` = Retained, `5,174` customers, **73.46%**).
* **Headline Outcome:** A tuned, class-balanced Random Forest (`max_depth=10`, `min_samples_leaf=20`, `n_estimators=200`) achieved **ROC-AUC = 0.8427**, **F1 = 0.6396** at `τ = 0.50`, and **Recall = 0.9144** at the cost-optimal threshold `τ = 0.25`.
* **Cost-of-Error Framing:** Under a 10:1 asymmetric business cost assumption (**$500** False Negative lost LTV vs. **$50** False Positive retention offer), lowering the decision threshold from `0.50` to `0.25` reduces missed churners (`FN`) from `83` to `32` on the `1,409`-customer holdout test set.

### Page 2 — Data Cleaning, Target Validation & Leakage Audit
* **Cleaning Rules (Day 33):** Stripped whitespace across all `18` string columns; verified `0` exact row duplicates and `0` duplicate `customerID` keys; converted `TotalCharges` from `object` to `float64` and imputed `$0.00` for `11` accounts with `tenure == 0`; validated binary `Churn` labels with **0.00% variance** in churn rate before and after cleaning (`26.54%`).
* **Statistical Feature Ranking (Day 35):**
  * **Top Categorical Drivers (Cramér's V):** `Contract` (`0.4101`), `OnlineSecurity` (`0.3474`), `TechSupport` (`0.3429`), `InternetService` (`0.3225`), `PaymentMethod` (`0.3034`).
  * **Numeric Drivers (Mann-Whitney U, Point-Biserial r):** `tenure` (`r = -0.3522`, `p = 2.42e-208`), `MonthlyCharges` (`r = +0.1934`, `p = 3.31e-54`), `TotalCharges` (`r = -0.1983`, `p = 5.69e-83`).
* **Leakage & Exclusion Decisions:** Dropped `customerID` (identifier memorization), `gender` (`p = 0.4866`), and `PhoneService` (`p = 0.3388`). Flagged `tenure == 0` boundary accounts as requiring a 30-day maturation window before live scoring.

### Page 3 — Exploratory Data Analysis & Feature Engineering
* **Core EDA Insights (Day 34):**
  * `Month-to-month` contracts churn at **42.71%** vs. `11.27%` (`One year`) and `2.83%` (`Two year`).
  * Half of all churned customers leave within the first **10 months** (median `tenure = 10.0` vs. `38.0` for retained).
  * `Fiber optic` users churn at **41.89%** vs. `18.96%` (`DSL`) and pay **$13.17/month more** on average.
  * `Electronic check` users churn at **45.29%** vs. `15.24%` (`Credit card automatic`).
* **Engineered Features (Day 36 — 9 New Predictors):** `Tenure_Cohort`, `Total_AddOn_Services`, `Security_Support_Bundle`, `Total_Active_Services`, `Avg_Charge_Per_Service`, `Charge_Drift_Ratio`, `Is_Auto_Payment`, `High_Risk_Fiber_MTM` (3.8x churn multiplier: **54.61%** vs. **14.38%**), and `Has_Family_Ties`.

### Page 4 — Reproducible Preprocessing Pipeline (Day 37)
* **Split Strategy:** Stratified **80% / 20%** train/test split (`random_state=42`, `stratify=y`):
  * **Training Set:** `5,634` rows (`1,495` churned, `26.54%`)
  * **Holdout Test Set:** `1,409` rows (`374` churned, `26.54%`)
* **Scikit-learn `ColumnTransformer` (Fit Strictly on `X_train` Only):**
  * `num` (`8` columns): `SimpleImputer(strategy='median')` → `StandardScaler()`
  * `bin` (`4` columns): `SimpleImputer(strategy='most_frequent')`
  * `cat` (`14` columns): `SimpleImputer(strategy='most_frequent')` → `OneHotEncoder(drop='first', handle_unknown='ignore')`
  * **Final Output Matrix:** `39` clean numeric features with `0` missing values.

### Page 5 — Final Consolidated Model Evaluation Table (Holdout Test Set, N = 1,409)

| Model | Threshold (τ) | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | TN | FP | FN | TP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Dummy Classifier (Majority Class `0`)** | — | `73.46%` | `0.0000` | `0.0000` | `0.0000` | `0.5000` | `0.2654` | `1,035` | `0` | `374` | `0` |
| **Baseline Logistic Regression (Day 38)** | `0.50` | `79.70%` | `0.6477` | `0.5160` | `0.5744` | `0.8423` | — | `930` | `105` | `181` | `193` |
| **Decision Tree — Unconstrained (Day 39)** | `0.50` | `72.82%` | `0.4885` | `0.5134` | `0.5007` | `0.6591` | — | `834` | `201` | `182` | `192` |
| **Decision Tree — Pruned (`d=5, leaf=20`)** | `0.50` | `79.70%` | `0.6507` | `0.5080` | `0.5706` | `0.8293` | — | `933` | `102` | `184` | `190` |
| **Random Forest — Default (`100` trees)** | `0.50` | `78.35%` | `0.6146` | `0.4947` | `0.5481` | `0.8200` | — | `919` | `116` | `189` | `185` |
| **Random Forest — Regularized (`d=8, leaf=10`)** | `0.50` | **80.27%** | **0.6655** | `0.5160` | `0.5813` | **0.8439** | — | `938` | `97` | `181` | `193` |
| **Random Forest — Reg + Balanced (Day 40)** | `0.50` | `76.51%` | `0.5400` | `0.7754` | `0.6367` | `0.8427` | **0.6579** | `788` | `247` | `84` | `290` |
| **Tuned Best RF (`d=10, leaf=20, bal`, Day 42)** | `0.50` | `76.72%` | `0.5429` | `0.7781` | **0.6396** | `0.8427` | `0.6538` | `790` | `245` | `83` | `291` |
| **Tuned Best RF — Cost-Optimal Threshold** | **`0.25`** | `62.38%` | `0.4071` | **0.9144** | `0.5634` | `0.8427` | `0.6538` | `537` | `498` | **`32`** | **`342`** |

* **Cross-Validation Stability (Day 42):** `RandomizedSearchCV` (`5-fold StratifiedKFold`, `12` configs, `60` fits) achieved best mean CV **ROC-AUC = 0.8461 ± 0.0102** with a tight train–validation gap (`0.0374`).

### Page 6 — Interpretability, Error Analysis & Limitations
* **Top Predictive Signals:** Engineered `High_Risk_Fiber_MTM`, `tenure`, `TotalCharges`, `Avg_Charge_Per_Service`, `InternetService_Fiber optic`, `MonthlyCharges`, and `PaymentMethod_Electronic check`.
* **Error Patterns:**
  * *False Positives:* Short-tenure `Month-to-month` / `Fiber optic` accounts that match high-risk profiles but remained active during the snapshot.
  * *False Negatives:* Longer-tenure or contract accounts that churned due to unobserved external factors (competitor offers, relocation, service outages).
* **Limitations:** Cross-sectional snapshot (no monthly usage trajectories or support ticket logs), observational association rather than causation, right-censoring of newer customers, and collinearity between `tenure` and `TotalCharges`.

### Page 7 — Responsible AI Workflow & Monitoring Plan
* **Tiered Interventions:** Tier 1 (`prob ≥ 0.65`, mandatory human review & concierge outreach), Tier 2 (`0.25–0.64`, automated low-cost nudges such as Auto-Pay incentives and onboarding checks), Tier 3 (`< 0.25`, standard lifecycle engagement).
* **Privacy & Fairness:** Excluded `gender`, minimized PII, prohibited punitive use, monitored proxy bias across `SeniorCitizen` and `Electronic check`, and enforced Human-in-the-Loop override authority.
* **Drift Monitoring:** Monthly `PSI` on core inputs (`> 0.10` warning, `> 0.25` critical), monthly prediction drift (`±5 pp` vs. `26.54%` baseline), and quarterly retraining if lagging `ROC-AUC < 0.78` or `Recall < 0.80`.

---

## 3. 6-Slide Presentation Blueprint & Speaker Notes

* **Slide 1 — Title & Executive Snapshot**
  * *Visual:* Project title, tech stack badges, headline KPI row (`7,043` customers, `26.54%` churn rate, `0.8427` ROC-AUC, `91.4%` Recall at `τ = 0.25`).
  * *Speaker Note:* Frame the shift from reactive churn reporting to proactive early-warning prediction aligned with asymmetric retention economics.
* **Slide 2 — Data Quality, Leakage Audit & Feature Engineering**
  * *Visual:* Pipeline flow diagram (`Excel → Cleaning → Statistical Audit → 9 New Features → ColumnTransformer → 39 Model Features`).
  * *Speaker Note:* Highlight zero record loss on the 11 `TotalCharges` blanks, exclusion of `gender`/`PhoneService`/`customerID`, and why `High_Risk_Fiber_MTM` became the strongest engineered predictor.
* **Slide 3 — What Drives Customer Churn? (EDA & Stats)**
  * *Visual:* Embed `day34_churn_eda_dashboard.png` (Contract duration, Internet + TechSupport, Tenure distribution, Correlation heatmap).
  * *Speaker Note:* Emphasize the three core risk multipliers: `Month-to-month` (`42.7%`), `Fiber optic` (`41.9%`), and `Electronic check` (`45.3%`), plus the 10-month median churn tenure.
* **Slide 4 — Model Comparison & Tuning Results**
  * *Visual:* Summary bar chart / table comparing Dummy → Logistic Regression → Decision Tree → Default RF → Tuned Balanced RF (`day42_cv_tuning_results.png`).
  * *Speaker Note:* Explain why accuracy alone (`73.5%` for predicting zero churn) is misleading and why leaf regularization (`max_depth=10`, `min_samples_leaf=20`) eliminated overfitting.
* **Slide 5 — Cost-Optimal Threshold & Error Analysis**
  * *Visual:* Embed `day41_evaluation_and_threshold.png` (PR curve, Cost vs. Threshold curve, Final Confusion Matrix at `τ = 0.25`).
  * *Speaker Note:* Walk through the 10:1 cost ratio (`$500` FN vs. `$50` FP), showing how lowering `τ` from `0.50` to `0.25` cuts missed churners from `83` to `32`.
* **Slide 6 — Responsible Action Plan & Monitoring Roadmap**
  * *Visual:* Tier 1 / Tier 2 / Tier 3 intervention matrix + Governance checklist (`HITL`, `PSI` drift, `gender` excluded).
  * *Speaker Note:* Close by emphasizing that predictions support human-reviewed retention workflows rather than automated punitive decisions.

---

## 4. Repository `README.md` Template

```markdown
# Telco Customer Churn Prediction (End-to-End ML Pipeline)

An end-to-end, leak-free machine learning solution predicting customer churn on the IBM Telco Customer Churn dataset (`7,043` records, `26.54%` churn rate). Built as Phase 3 (Days 31–45) of the Data Analytics & Data Science Internship.

## Key Results
- **Best Model:** Tuned Class-Balanced Random Forest (`n_estimators=200`, `max_depth=10`, `min_samples_leaf=20`, `max_features='sqrt'`)
- **5-Fold Stratified CV ROC-AUC:** `0.8461 ± 0.0102`
- **Holdout Test Performance (`τ = 0.50`):** `ROC-AUC = 0.8427` | `F1 = 0.6396` | `Recall = 0.7781`
- **Cost-Optimal Holdout (`τ = 0.25`):** `Recall = 0.9144` (`342/374` churners caught; `FN` reduced from `83` to `32`)

## Pipeline Overview
1. **Data Cleaning & Target Validation:** Imputed 11 `TotalCharges` blanks (`tenure == 0`) with `$0.00`; validated zero duplicates and `0.00%` target shift.
2. **Statistical & Leakage Audit:** Cramér's V & Mann-Whitney U tests; excluded `customerID`, `gender`, and `PhoneService`.
3. **Feature Engineering:** Created 9 domain features including `High_Risk_Fiber_MTM`, `Tenure_Cohort`, `Total_AddOn_Services`, and `Avg_Charge_Per_Service`.
4. **Leak-Free Preprocessing:** Scikit-learn `ColumnTransformer` fit strictly on the 80% stratified training set.
5. **Modeling & Tuning:** Benchmarked Dummy, Logistic Regression, Decision Tree, and Random Forest via `RandomizedSearchCV`.
6. **Responsible AI & Monitoring:** Tiered CRM interventions, human-in-the-loop review, proxy bias checks, and monthly PSI drift monitoring.

## Quickstart
```bash
git clone https://github.com/<your-username>/Telco-Customer-Churn-Prediction.git
cd Telco-Customer-Churn-Prediction
pip install -r requirements.txt
python src/day33_clean_and_validate.py
python src/day36_feature_engineering.py
python src/day37_preprocessing_pipeline.py
python src/day42_cv_tuning.py
```
```

---

## 5. Mentor Presentation Q&A Cheat Sheet

* **Why not choose the model with the highest Accuracy (`80.27%`)?**  
  At `26.54%` churn, accuracy rewards predicting the majority class (`0`). The regularized balanced RF with `τ = 0.25` sacrifices accuracy (`62.38%`) to catch **91.44%** of true churners (`FN = 32` vs. `181` in the baseline), dramatically reducing total business loss.
* **How did you prevent data leakage?**  
  Excluded `customerID`, separated the 80/20 stratified holdout set before fitting any imputer/scaler/encoder, performed hyperparameter search and threshold tuning strictly on 5-fold CV inside `X_train`, and touched `X_test` only for final evaluation.
* **Why did you drop `gender` and `PhoneService`?**  
  Both failed Chi-Square independence tests (`p = 0.4866` and `p = 0.3388`, Cramér's V ≈ `0.01`). Removing `gender` also advances data minimization and fairness goals without sacrificing predictive power.