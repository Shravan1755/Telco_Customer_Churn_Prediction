
# Telco Customer Churn Prediction & Retention Analytics 

**Author / Intern:** Shravan Suhas Choudhari  
**Program:** Data Science & Analytics Internship (Days 31–60)  
**Institute:** TechnoSignia Software Training Institute, Pune, Maharashtra  

---

## Project Overview
Acquiring a new telecom customer costs **5x to 7x more** than retaining an existing one. Out of **7,043 customers**, **1,869 (26.54%)** have churned. This project builds an end-to-end, leak-free machine learning pipeline to predict churn probability, optimize the decision threshold around real business costs (**$500** missed churner vs. **$50** false alarm), and deploy an interactive **Power BI Star-Schema Dashboard** with a 3-tier retention action queue.

---

## Key Business Insights (EDA)
* **Contract Type:** Month-to-month customers churn at **42.7%**, compared to **2.8%** for Two-year contracts (15× gap).
* **Tenure Cohort:** New customers (**0–12 months**) churn at **47.4%**, vs. **9.5%** for loyal users (**49–72 months**).
* **Fiber Optic + MTM:** Customers with both Fiber optic internet and Month-to-month contracts churn at **54.6%**, motivating our #1 engineered feature (`High_Risk_Fiber_MTM`).
* **Payment Method:** Manual electronic check users churn at **34.7%**, compared to **16.0%** for Auto-Pay customers.

---

## Model Benchmark (Holdout Test Set, N = 1,409)

| Model | Threshold | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Expected Cost |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Dummy (Majority Class) | 0.50 | 73.46% | 0.0000 | 0.0000 | 0.0000 | 0.5000 | $187,000 |
| Logistic Regression | 0.50 | 79.70% | 0.6477 | 0.5160 | 0.5744 | 0.8423 | $95,750 |
| Decision Tree (Pruned: d=5) | 0.50 | 79.70% | 0.6507 | 0.5080 | 0.5706 | 0.8293 | $97,100 |
| Random Forest (Tuned Balanced) | 0.50 | 76.72% | 0.5429 | 0.7781 | 0.6396 | 0.8427 | $53,750 |
| **Random Forest (Cost-Optimal)** | **0.25** | **62.38%** | **0.4071** | **0.9144** | **0.5634** | **0.8427** | **$40,900** |

* **Top Predictive Features:** `High_Risk_Fiber_MTM` (14.7%), `tenure` (13.5%), `TotalCharges` (9.1%), and `Contract_Two year` (8.8%).
* **Business Impact:** Lowering the threshold from `0.50` to `0.25` reduces missed churners (**FN**) from **83 to 32** and cuts expected holdout test-set cost from **$53,750 to $40,900** (saving **$12,850** per 1,409 customers).

---

## 3-Tier Retention Action Framework
* **Tier 1 — Critical Risk (`Prob >= 0.65`):** Mandatory human-in-the-loop review + proactive outreach with contract upgrade / free TechSupport trial.
* **Tier 2 — Elevated Risk (`0.25 <= Prob < 0.65`):** Low-cost automated onboarding tips and Auto-Pay credit nudges.
* **Tier 3 — Low Risk (`Prob < 0.25`):** Standard lifecycle care (zero wasted discount spend).

---

## Repository Contents
```text
├── README.md
├── telco_customer_churn.csv                                # Raw dataset (7,043 rows)
├── cleaned_telco_customer_churn.csv                        # Cleaned dataset
├── featured_telco_customer_churn.csv                       # Engineered dataset
├── train_processed_churn.csv                               # Scaled & encoded train split (80%)
├── test_processed_churn.csv                                # Scaled & encoded test split (20%)
├── Telco_Churn_PowerBI_StarSchema.xlsx                     # 4-table BI star-schema workbook
├── churn_dashboard_theme.json                              # Custom Power BI theme (Navy/Teal/Crimson)
├── Telco_Customer_Churn_Prediction_Final_Report.docx       # Final technical Word report
├── Telco_Customer_Churn_Prediction_Presentation.pptx       # 5-slide executive presentation
└── day33_preprocessing_log.json                            # Preprocessing pipeline log
```

---
