# Project 1: Loan Default Prediction & Risk Analytics

## Overview
This project builds a **machine-learning pipeline** to predict whether a loan applicant will default on their loan. It covers the full data-science lifecycle — from data generation and cleaning through exploratory analysis, model building, evaluation, and risk segmentation.

**Models used:** Logistic Regression and Random Forest Classifier.

## Project Structure
```
Project1_Loan_Default_Prediction/
├── data/
│   ├── generate_dataset.py    # Creates the synthetic loan dataset
│   └── loan_data.csv          # Generated dataset (10,000+ rows)
├── images/                    # All plots/charts saved here automatically
├── loan_default_analysis.py   # Main analysis script (run this)
├── requirements.txt           # Python dependencies
└── README.md                  # You are here
```

## Dataset
The dataset contains **10,000 synthetic loan records** with realistic correlations:
| Column | Description |
|--------|-------------|
| loan_id | Unique loan identifier |
| age | Borrower age (21–65) |
| income | Annual income ($) |
| employment_length | Years at current employer |
| loan_amount | Loan amount ($) |
| interest_rate | Annual interest rate (%) |
| loan_term | Loan term in months |
| credit_score | Credit score (300–850) |
| dti_ratio | Debt-to-income ratio (%) |
| num_credit_lines | Number of open credit lines |
| missed_payments | Missed payments in last 2 years |
| home_ownership | rent / own / mortgage |
| loan_purpose | debt_consolidation / credit_card / home_improvement / major_purchase / other |
| default | 0 = No default, 1 = Default (target) |

## How to Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Generate the dataset
```bash
python data/generate_dataset.py
```
This creates `data/loan_data.csv`.

### 3. Run the full analysis
```bash
python loan_default_analysis.py
```

## What the Analysis Does
1. **Data Loading & Exploration** — shape, types, missing values, summary stats
2. **Data Cleaning** — fills missing values, removes duplicates, fixes types
3. **EDA** — distributions, correlation heatmap, default rates by category, box plots
4. **Feature Engineering** — loan-to-income ratio, composite credit risk score, age bins, one-hot encoding
5. **Model Building** — trains Logistic Regression and Random Forest
6. **Model Evaluation** — ROC curves, AUC scores, confusion matrices, feature importance
7. **Risk Segmentation** — classifies borrowers into Low / Medium / High risk buckets

## Expected Outputs

### Console
A clean, report-style printout with section headers, classification reports, and a risk-segment summary table.

### Plots (saved to `images/`)
| File | Description |
|------|-------------|
| default_distribution.png | Bar chart of default vs non-default |
| numeric_distributions.png | Histograms of age, income, credit score |
| correlation_heatmap.png | Heatmap of feature correlations |
| default_by_home_ownership.png | Default rate by ownership type |
| default_by_loan_purpose.png | Default rate by loan purpose |
| boxplots_by_default.png | Credit score, income, DTI by default status |
| roc_curves.png | ROC curves for both models |
| confusion_matrices.png | Side-by-side confusion matrices |
| feature_importance.png | Top 15 features from Random Forest |
| risk_segmentation.png | Default rate across risk segments |

## Technologies Used
- **Python 3.x**
- **pandas** — data manipulation
- **NumPy** — numerical operations
- **scikit-learn** — machine learning models and metrics
- **matplotlib & seaborn** — data visualisation
