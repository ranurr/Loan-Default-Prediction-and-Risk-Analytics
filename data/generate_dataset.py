"""
generate_dataset.py
--------------------
Generates a realistic synthetic loan dataset with 10,000 rows.

The data has built-in correlations so that risky borrower profiles
(low credit score, high DTI, many missed payments) are more likely
to default.  This makes the downstream ML models actually learn
something meaningful.

Run:
    python data/generate_dataset.py
Output:
    data/loan_data.csv
"""

import numpy as np
import pandas as pd
import os

# ---------- reproducibility ----------
np.random.seed(42)

N = 10_000  # number of rows

# ====================================================================
# 1.  Generate base borrower features
# ====================================================================

loan_id = [f"LN{str(i).zfill(6)}" for i in range(1, N + 1)]

# Age: 21-65, slightly right-skewed (more younger borrowers)
age = np.clip(np.random.normal(loc=38, scale=12, size=N), 21, 65).astype(int)

# Annual income ($): log-normal so most earn 30-80k with some high earners
income = np.clip(np.random.lognormal(mean=10.8, sigma=0.5, size=N), 15_000, 300_000).astype(int)

# Employment length (years): 0-30
employment_length = np.clip(np.random.exponential(scale=5, size=N), 0, 30).astype(int)

# Loan amount ($): correlated with income (people borrow relative to what they earn)
loan_amount = np.clip(
    income * np.random.uniform(0.1, 0.8, size=N) + np.random.normal(0, 3000, size=N),
    1_000, 200_000
).astype(int)

# Credit score: 300-850, roughly normal centred at 680
credit_score = np.clip(np.random.normal(loc=680, scale=80, size=N), 300, 850).astype(int)

# Interest rate (%): inversely related to credit score
# Lower credit score → higher interest rate (realistic!)
base_rate = 18 - (credit_score - 300) / (850 - 300) * 14  # maps 300->18%, 850->4%
interest_rate = np.clip(
    base_rate + np.random.normal(0, 1.5, size=N), 3.0, 25.0
).round(2)

# Loan term (months): common values
loan_term = np.random.choice([12, 24, 36, 48, 60], size=N, p=[0.05, 0.15, 0.35, 0.25, 0.20])

# DTI ratio: debt-to-income, higher for riskier borrowers
dti_ratio = np.clip(np.random.normal(loc=20, scale=10, size=N), 1, 60).round(2)

# Number of open credit lines
num_credit_lines = np.clip(np.random.poisson(lam=5, size=N), 0, 30)

# Missed payments in last 2 years: most people have 0
missed_payments = np.random.choice(
    range(0, 11), size=N,
    p=[0.45, 0.20, 0.12, 0.08, 0.05, 0.04, 0.02, 0.015, 0.01, 0.01, 0.005]
)

# Home ownership
home_ownership = np.random.choice(
    ["rent", "own", "mortgage"], size=N, p=[0.40, 0.20, 0.40]
)

# Loan purpose
loan_purpose = np.random.choice(
    ["debt_consolidation", "credit_card", "home_improvement", "major_purchase", "other"],
    size=N,
    p=[0.35, 0.25, 0.15, 0.15, 0.10]
)

# ====================================================================
# 2.  Generate the target variable (default) with realistic correlations
# ====================================================================
# We build a "risk score" from the features and convert it to a
# probability of default using a logistic (sigmoid) function.

# Normalise features to 0-1 range for combining
norm_credit   = (credit_score - 300) / 550       # higher = safer
norm_dti      = (dti_ratio - 1) / 59              # higher = riskier
norm_missed   = missed_payments / 10               # higher = riskier
norm_income   = (income - 15_000) / 285_000        # higher = safer
norm_rate     = (interest_rate - 3) / 22           # higher = riskier

# Linear combination — positive means riskier
risk_score = (
    -2.0 * norm_credit     # good credit reduces risk
    + 1.5 * norm_dti       # high DTI increases risk
    + 2.5 * norm_missed    # missed payments strongly increase risk
    - 0.8 * norm_income    # higher income reduces risk
    + 1.0 * norm_rate      # high interest rate = riskier
    + np.random.normal(0, 0.5, size=N)  # random noise
)

# Sigmoid to get probability
prob_default = 1 / (1 + np.exp(-risk_score))

# Sample default (0 or 1) from the probability — gives ~20-25% default rate
default = (np.random.rand(N) < prob_default).astype(int)

# ====================================================================
# 3.  Introduce a small amount of missing values (realistic)
# ====================================================================
# Randomly set ~2% of some columns to NaN
rng = np.random.default_rng(42)

income_f         = income.astype(float)
employment_f     = employment_length.astype(float)
credit_score_f   = credit_score.astype(float)

income_f[rng.choice(N, size=int(N * 0.02), replace=False)]       = np.nan
employment_f[rng.choice(N, size=int(N * 0.015), replace=False)]  = np.nan
credit_score_f[rng.choice(N, size=int(N * 0.01), replace=False)] = np.nan

# ====================================================================
# 4.  Assemble and save
# ====================================================================
df = pd.DataFrame({
    "loan_id":            loan_id,
    "age":                age,
    "income":             income_f,
    "employment_length":  employment_f,
    "loan_amount":        loan_amount,
    "interest_rate":      interest_rate,
    "loan_term":          loan_term,
    "credit_score":       credit_score_f,
    "dti_ratio":          dti_ratio,
    "num_credit_lines":   num_credit_lines,
    "missed_payments":    missed_payments,
    "home_ownership":     home_ownership,
    "loan_purpose":       loan_purpose,
    "default":            default,
})

# Add a handful of duplicate rows (will be cleaned in analysis)
duplicates = df.sample(n=50, random_state=42)
df = pd.concat([df, duplicates], ignore_index=True)

# Save to CSV
output_dir = os.path.dirname(os.path.abspath(__file__))
output_path = os.path.join(output_dir, "loan_data.csv")
df.to_csv(output_path, index=False)

print(f"Dataset generated: {output_path}")
print(f"Shape: {df.shape}")
print(f"Default rate: {df['default'].mean():.2%}")
print(f"Missing values:\n{df.isnull().sum()[df.isnull().sum() > 0]}")
print(f"Duplicate rows added: 50")
