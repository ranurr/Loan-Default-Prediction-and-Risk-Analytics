# loan_default_analysis.py
# predicting loan defaults using lending club data
# ravneet - data science project
# steps: load data, clean it, eda, feature eng, build models, evaluate, risk segmentation

import os
import warnings
import json
import math
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
# from sklearn.ensemble import GradientBoostingClassifier  # tried this but didnt work well
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_curve,
    roc_auc_score,
    accuracy_score,
    precision_score,
    recall_score,
)

warnings.filterwarnings("ignore")

# plot settings
sns.set_style("whitegrid")
plt.rcParams.update({"figure.dpi": 120, "savefig.bbox": "tight"})


def print_header(title):
    w = 70
    print("\n" + "=" * w)
    print("  " + title)
    print("=" * w)


# setup file paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
dataPath = os.path.join(BASE_DIR, "data", "loans50k_real.csv")
IMAGE_DIR = os.path.join(BASE_DIR, "images")
DATA_DIR = os.path.join(BASE_DIR, "data")
os.makedirs(IMAGE_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)


if __name__ == "__main__":
    pass  # runs top level


# =====================================================================
# STEP 1 : LOAD THE DATA
# =====================================================================
print_header("STEP 1: Data Loading & Initial Exploration")

# read the csv
loan_data = pd.read_csv(dataPath)
df = loan_data.copy()  # keep original just in case

numRows = df.shape[0]
numCols = df.shape[1]
print(f"\nDataset shape: {numRows} rows, {numCols} columns")
print("\nColumn types:")
print(df.dtypes)
print("")
print("First 5 rows:")
print(df.head())

# check missing values
missing_vals = df.isnull().sum()
missing_pct = (missing_vals / len(df) * 100).round(2)
missing_df = pd.DataFrame({"count": missing_vals, "pct": missing_pct})
print("\nMissing values (cols that have some):")
print(missing_df[missing_df["count"] > 0])

# check duplicates
numDupes = df.duplicated().sum()
print(f"\nDuplicate rows: {numDupes}")

print()
print("Summary stats:")
print(df.describe().round(2))


# =====================================================================
# STEP 2 : DATA CLEANING
# =====================================================================
print_header("STEP 2: Data Cleaning")

# get rid of duplicates
df = df.drop_duplicates()
print("After dropping duplicates: {} rows".format(df.shape[0]))

# look at status distribution
print("\nStatus distribution before filtering:")
statusCounts = df['status'].value_counts()
for s in statusCounts.index:
    print(f"  {s}: {statusCounts[s]}")

# we only want completed loans - fully paid, charged off, default
# current and late loans are still ongoing so we drop those
keep_statuses = ['Fully Paid', 'Charged Off', 'Default']
df = df[df['status'].isin(keep_statuses)].copy()
print(f"\nAfter filtering: {df.shape[0]} rows")

# create the target variable - 1 means they defaulted
# tried using .map first but this lambda way is cleaner imo
# df['default'] = df['status'].map({'Fully Paid': 0, 'Charged Off': 1, 'Default': 1})
df['default'] = df['status'].apply(lambda x: 1 if x in ['Charged Off', 'Default'] else 0)

print(f"\nDefault distribution:")
print(df['default'].value_counts())
defaultRate = df['default'].mean()
print(f"Default rate: {defaultRate:.2%}")

# drop columns that we dont need for prediction
# loanID = just an id, status = already encoded, totalPaid = would be data leakage, state = too many categories
colsToDrop = ['loanID', 'status', 'totalPaid', 'state']
df = df.drop(columns=colsToDrop)
print(f"\nDropped: {colsToDrop}")

# handle missing values
# for numeric columns fill with median
numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
for col in numeric_cols:
    if df[col].isnull().any():
        medVal = df[col].median()
        df[col] = df[col].fillna(medVal)
        print(f"  Filled {col} nulls with median = {medVal:.2f}")

# for categorical fill with mode
cat_cols = df.select_dtypes(include=['object']).columns.tolist()
for col in cat_cols:
    if df[col].isnull().any():
        modeVal = df[col].mode()[0]
        df[col] = df[col].fillna(modeVal)
        print("  Filled {} nulls with mode = {}".format(col, modeVal))

# clean up term column - its like ' 36 months' need to make it just the number
df['term'] = df['term'].str.strip().str.replace(' months', '', regex=False).astype(int)
print(f"\nTerm values after cleaning: {df['term'].unique()}")

# clean employment length - convert to numeric
def convert_emp_length(val):
    """convert employment length string to number"""
    if pd.isna(val):
        return np.nan
    val = str(val).strip()
    if val == '10+ years':
        return 10
    elif val == '< 1 year':
        return 0
    else:
        # try to grab the number from the string
        try:
            return int(val.split(' ')[0])
        except:
            return np.nan

df['length'] = df['length'].apply(convert_emp_length)
df['length'] = df['length'].fillna(df['length'].median())
print(f"Employment length range: {df['length'].min()} to {df['length'].max()}")

print(f"\nCleaned dataset: {df.shape}")
print(f"Missing values left: {df.isnull().sum().sum()}")


# =====================================================================
# STEP 3 : EXPLORATORY DATA ANALYSIS
# =====================================================================
print_header("STEP 3: Exploratory Data Analysis (EDA)")

# --- 3a. default distribution chart ---
default_counts = df['default'].value_counts()
print(f"\nDefault counts:\n{default_counts}")
print(f"Default rate: {defaultRate:.2%}")

fig, ax = plt.subplots(figsize=(6, 4))
colors = ['#2ecc71', '#e74c3c']
default_counts.plot(kind='bar', color=colors, edgecolor='black', ax=ax)
ax.set_title('Loan Default Distribution', fontsize=14, fontweight='bold')
ax.set_xlabel('Default (0=No, 1=Yes)')
ax.set_ylabel('Count')
ax.set_xticklabels(['No Default', 'Default'], rotation=0)
# put count labels on the bars
for i, v in enumerate(default_counts):
    ax.text(i, v + 200, f"{v} ({v/len(df):.1%})", ha='center', fontweight='bold')
plt.savefig(os.path.join(IMAGE_DIR, 'default_distribution.png'))
plt.close()
print("saved default_distribution.png")

# --- 3b. numeric feature distributions ---
fig, axes = plt.subplots(1, 3, figsize=(16, 4))
numFeatures = ['amount', 'income', 'rate']
numColors = ['#3498db', '#e67e22', '#9b59b6']
for idx in range(len(numFeatures)):
    col = numFeatures[idx]
    c = numColors[idx]
    axes[idx].hist(df[col], bins=30, color=c, edgecolor='black', alpha=0.8)
    axes[idx].set_title(f'Distribution of {col}', fontsize=12, fontweight='bold')
    axes[idx].set_xlabel(col)
    axes[idx].set_ylabel('Count')
plt.tight_layout()
plt.savefig(os.path.join(IMAGE_DIR, 'numeric_distributions.png'))
plt.close()
print("saved numeric_distributions.png")

# --- 3c. correlation heatmap ---
# picked the most interesting numeric columns for this
corr_cols = ['amount', 'rate', 'income', 'debtIncRat', 'delinq2yr',
             'inq6mth', 'openAcc', 'pubRec', 'revolRatio', 'totalAcc',
             'totalBal', 'length', 'default']
corr_matrix = df[corr_cols].corr()

fig, ax = plt.subplots(figsize=(12, 10))
sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='RdBu_r',
            center=0, linewidths=0.5, ax=ax)
ax.set_title('Correlation Heatmap', fontsize=14, fontweight='bold')
plt.savefig(os.path.join(IMAGE_DIR, 'correlation_heatmap.png'))
plt.close()
print("saved correlation_heatmap.png")

# --- 3d. default rate by grade ---
# this is one of the most important charts - grade should be very predictive
grade_default = df.groupby('grade')['default'].mean().sort_index()
print("\nDefault rate by grade:")
for g, r in grade_default.items():
    print("  Grade {}: {:.2%}".format(g, r))

fig, ax = plt.subplots(figsize=(8, 5))
grade_default.plot(kind='bar', color='#3498db', edgecolor='black', ax=ax)
ax.set_title('Default Rate by Loan Grade', fontsize=14, fontweight='bold')
ax.set_xlabel('Grade')
ax.set_ylabel('Default Rate')
ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
for i, v in enumerate(grade_default):
    ax.text(i, v + 0.005, f"{v:.1%}", ha='center', fontweight='bold')
plt.savefig(os.path.join(IMAGE_DIR, 'default_by_grade.png'))
plt.close()
print("saved default_by_grade.png")

# --- 3e. default rate by home ownership ---
homeDefault = df.groupby('home')['default'].mean().sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(6, 4))
homeDefault.plot(kind='bar', color='#e67e22', edgecolor='black', ax=ax)
ax.set_title('Default Rate by Home Ownership', fontsize=14, fontweight='bold')
ax.set_xlabel('Home Ownership')
ax.set_ylabel('Default Rate')
ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
for i, v in enumerate(homeDefault):
    ax.text(i, v + 0.003, "{:.2%}".format(v), ha='center', fontweight='bold')
plt.savefig(os.path.join(IMAGE_DIR, 'default_by_home_ownership.png'))
plt.close()
print("saved default_by_home_ownership.png")

# --- 3f. default rate by loan purpose ---
purpose_default = df.groupby('reason')['default'].mean().sort_values(ascending=False)
# TODO: maybe add a horizontal line for overall default rate
fig, ax = plt.subplots(figsize=(10, 5))
purpose_default.plot(kind='bar', color='#9b59b6', edgecolor='black', ax=ax)
ax.set_title('Default Rate by Loan Purpose', fontsize=14, fontweight='bold')
ax.set_xlabel('Loan Purpose')
ax.set_ylabel('Default Rate')
ax.set_xticklabels(ax.get_xticklabels(), rotation=35, ha='right')
for i, v in enumerate(purpose_default):
    ax.text(i, v + 0.005, f"{v:.1%}", ha='center', fontweight='bold', fontsize=8)
plt.savefig(os.path.join(IMAGE_DIR, 'default_by_loan_purpose.png'))
plt.close()
print("saved default_by_loan_purpose.png")

# --- 3g. box plots ---
# comparing defaulters vs non-defaulters on key features
print("")
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
box_features = ['rate', 'income', 'debtIncRat']
for i in range(3):
    feat = box_features[i]
    sns.boxplot(x='default', y=feat, data=df, ax=axes[i],
                hue='default', legend=False,
                palette=['#2ecc71', '#e74c3c'])
    axes[i].set_title(f'{feat} by Default Status', fontsize=12, fontweight='bold')
    axes[i].set_xlabel('Default (0=No, 1=Yes)')
plt.tight_layout()
plt.savefig(os.path.join(IMAGE_DIR, 'boxplots_by_default.png'))
plt.close()
print("saved boxplots_by_default.png")


# =====================================================================
# STEP 4 : FEATURE ENGINEERING
# =====================================================================
print_header("STEP 4: Feature Engineering")

# loan to income ratio - seems like it should matter a lot
df['loan_to_income'] = df['amount'] / df['income']
df['loan_to_income'] = df['loan_to_income'].round(4)
avg_lti = df['loan_to_income'].mean()
print(f"loan_to_income created - avg: {avg_lti:.4f}")

# custom risk score - kinda just combining risky features together
# TODO: maybe try XGBoost later and see if it picks up these interactions automatically
df['risk_score'] = (
    df['rate'] * 100
    + df['debtIncRat']
    + df['delinq2yr'] * 5
    + df['pubRec'] * 10
    + df['inq6mth'] * 3
)
df['risk_score'] = df['risk_score'].round(2)
print(f"risk_score created - avg: {df['risk_score'].mean():.2f}")

# flag for people with high balances
# idk why but this works better than using the raw totalBal
threshold75 = df['totalBal'].quantile(0.75)
df['high_balance'] = 0
for idx in df.index:
    if df.loc[idx, 'totalBal'] > threshold75:
        df.loc[idx, 'high_balance'] = 1
pctHighBal = df['high_balance'].mean()
print(f"high_balance flag created (threshold: ${threshold75:,.0f})")
print(f"  {pctHighBal:.2%} have high balance")

# now encode categorical variables
print("\nEncoding categoricals...")
feature_df = df.copy()
feature_df = pd.get_dummies(feature_df, columns=['grade', 'home', 'reason', 'verified'],
                            drop_first=True)

# drop employment column - way too many unique job titles
feature_df = feature_df.drop(columns=['employment'])

# make sure bool columns are ints (get_dummies sometimes makes bools)
boolCols = feature_df.select_dtypes(include=['bool']).columns
for col in boolCols:
    feature_df[col] = feature_df[col].astype(int)

print(f"Shape after encoding: {feature_df.shape}")
print(f"Last 10 columns: {list(feature_df.columns[-10:])}")


# =====================================================================
# STEP 5 : MODEL BUILDING
# =====================================================================
print_header("STEP 5: Model Building")

# split features and target
X = feature_df.drop(columns=['default'])
y = feature_df['default']

print(f"Number of features: {X.shape[1]}")
print(f"Target: {y.value_counts().to_dict()}")

# 80/20 split with stratification
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\nTrain size: {X_train.shape[0]}")
print(f"Test size: {X_test.shape[0]}")
print()

# scale features - logistic regression needs this
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# --- logistic regression ---
print("--- Training Logistic Regression ---")
lr_model = LogisticRegression(max_iter=1000, random_state=42)
lr_model.fit(X_train_scaled, y_train)
lr_preds = lr_model.predict(X_test_scaled)
lr_probs = lr_model.predict_proba(X_test_scaled)[:, 1]

print("Logistic Regression done!")
print(classification_report(y_test, lr_preds, target_names=['No Default', 'Default']))

# --- random forest ---
print("--- Training Random Forest ---")
# tried n_estimators=100 first but 200 gave slightly better results
rf_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=12,
    random_state=42,
    n_jobs=-1
)
rf_model.fit(X_train, y_train)  # rf doesnt need scaled data
rf_preds = rf_model.predict(X_test)
rf_probs = rf_model.predict_proba(X_test)[:, 1]

print("Random Forest done!")
print(classification_report(y_test, rf_preds, target_names=['No Default', 'Default']))

# TODO: maybe try XGBoost later
# from xgboost import XGBClassifier
# xgb = XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1)


# =====================================================================
# STEP 6 : MODEL EVALUATION
# =====================================================================
print_header("STEP 6: Model Evaluation")

# auc scores
lr_auc = roc_auc_score(y_test, lr_probs)
rf_auc = roc_auc_score(y_test, rf_probs)
print(f"Logistic Regression AUC: {lr_auc:.4f}")
print(f"Random Forest AUC: {rf_auc:.4f}")

# other metrics
lr_accuracy = accuracy_score(y_test, lr_preds)
rf_accuracy = accuracy_score(y_test, rf_preds)
lr_precision = precision_score(y_test, lr_preds)
rf_precision = precision_score(y_test, rf_preds)
lr_recall = recall_score(y_test, lr_preds)
rf_recall = recall_score(y_test, rf_preds)

print("")
print(f"LR  - Acc: {lr_accuracy:.4f}, Prec: {lr_precision:.4f}, Recall: {lr_recall:.4f}")
print(f"RF  - Acc: {rf_accuracy:.4f}, Prec: {rf_precision:.4f}, Recall: {rf_recall:.4f}")

# this looks good - lets plot the roc curves
lr_fpr, lr_tpr, _ = roc_curve(y_test, lr_probs)
rf_fpr, rf_tpr, _ = roc_curve(y_test, rf_probs)

fig, ax = plt.subplots(figsize=(7, 6))
ax.plot(lr_fpr, lr_tpr, label=f'Logistic Regression (AUC={lr_auc:.3f})',
        linewidth=2, color='#3498db')
ax.plot(rf_fpr, rf_tpr, label=f'Random Forest (AUC={rf_auc:.3f})',
        linewidth=2, color='#e74c3c')
ax.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random Baseline')
ax.set_xlabel('False Positive Rate')
ax.set_ylabel('True Positive Rate')
ax.set_title('ROC Curves - Model Comparison', fontsize=14, fontweight='bold')
ax.legend()
plt.savefig(os.path.join(IMAGE_DIR, 'roc_curves.png'))
plt.close()
print("\nsaved roc_curves.png")

# confusion matrices side by side
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
modelPreds = [lr_preds, rf_preds]
modelNames = ['Logistic Regression', 'Random Forest']
cmapOptions = ['Blues', 'Reds']

for idx in range(2):
    cm = confusion_matrix(y_test, modelPreds[idx])
    sns.heatmap(cm, annot=True, fmt='d', cmap=cmapOptions[idx], ax=axes[idx],
                xticklabels=['No Default', 'Default'],
                yticklabels=['No Default', 'Default'])
    axes[idx].set_title('Confusion Matrix - {}'.format(modelNames[idx]), fontsize=12, fontweight='bold')
    axes[idx].set_xlabel('Predicted')
    axes[idx].set_ylabel('Actual')
plt.tight_layout()
plt.savefig(os.path.join(IMAGE_DIR, 'confusion_matrices.png'))
plt.close()
print("saved confusion_matrices.png")

# feature importance from random forest
importances = pd.Series(rf_model.feature_importances_, index=X.columns)
top15 = importances.nlargest(15)

fig, ax = plt.subplots(figsize=(8, 6))
top15.sort_values().plot(kind='barh', color='#2ecc71', edgecolor='black', ax=ax)
ax.set_title('Top 15 Feature Importances (Random Forest)', fontsize=14, fontweight='bold')
ax.set_xlabel('Importance')
plt.savefig(os.path.join(IMAGE_DIR, 'feature_importance.png'))
plt.close()
print("saved feature_importance.png")

# print top 10 features
print("\nTop 10 features:")
top10 = importances.nlargest(10)
rank = 1
for feat, imp in top10.items():
    print(f"  {rank}. {feat}: {imp:.4f}")
    rank += 1


# =====================================================================
# STEP 7 : RISK SEGMENTATION
# =====================================================================
print_header("STEP 7: Risk Segmentation")

# use rf model probabilities to group borrowers into risk categories
results_df = X_test.copy()
results_df['actual_default'] = y_test.values
results_df['default_prob'] = rf_probs

# create risk buckets - low medium high
results_df['risk_segment'] = pd.cut(
    results_df['default_prob'],
    bins=[0, 0.3, 0.6, 1.0],
    labels=['Low Risk', 'Medium Risk', 'High Risk'],
    include_lowest=True
)

# summary table for each segment
seg_summary = results_df.groupby('risk_segment', observed=True).agg(
    num_loans=('actual_default', 'count'),
    actual_defaults=('actual_default', 'sum'),
    default_rate=('actual_default', 'mean'),
    avg_prob=('default_prob', 'mean'),
).reset_index()

seg_summary['default_rate'] = seg_summary['default_rate'].map('{:.2%}'.format)
seg_summary['avg_prob'] = seg_summary['avg_prob'].map('{:.4f}'.format)

print("\nRisk Segment Summary:")
print(seg_summary.to_string(index=False))

# plot it
seg_rates = results_df.groupby('risk_segment', observed=True)['actual_default'].mean()
fig, ax = plt.subplots(figsize=(7, 5))
segColors = ['#2ecc71', '#f39c12', '#e74c3c']
seg_rates.plot(kind='bar', color=segColors, edgecolor='black', ax=ax)
ax.set_title('Actual Default Rate by Risk Segment', fontsize=14, fontweight='bold')
ax.set_xlabel('Risk Segment')
ax.set_ylabel('Default Rate')
ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
for i, v in enumerate(seg_rates):
    ax.text(i, v + 0.01, f"{v:.2%}", ha='center', fontweight='bold', fontsize=11)
plt.savefig(os.path.join(IMAGE_DIR, 'risk_segmentation.png'))
plt.close()
print("saved risk_segmentation.png")


# =====================================================================
# SAVE DATA FILES FOR DASHBOARD
# =====================================================================
print_header("Saving Data Files")

# metrics json
bestModelName = "Random Forest" if rf_auc > lr_auc else "Logistic Regression"
bestAuc = max(lr_auc, rf_auc)

metrics_dict = {
    'total_loans': int(len(df)),
    'default_rate': round(float(defaultRate), 4),
    'avg_loan_amount': round(float(df['amount'].mean()), 2),
    'avg_income': round(float(df['income'].mean()), 2),
    'best_model': bestModelName,
    'best_auc': round(float(bestAuc), 4),
    'lr_auc': round(float(lr_auc), 4),
    'rf_auc': round(float(rf_auc), 4),
    'lr_accuracy': round(float(lr_accuracy), 4),
    'rf_accuracy': round(float(rf_accuracy), 4),
    'lr_precision': round(float(lr_precision), 4),
    'rf_precision': round(float(rf_precision), 4),
    'lr_recall': round(float(lr_recall), 4),
    'rf_recall': round(float(rf_recall), 4),
}

metricsPath = os.path.join(DATA_DIR, 'metrics.json')
with open(metricsPath, 'w') as f:
    json.dump(metrics_dict, f, indent=2)
print(f"Saved metrics to {metricsPath}")

# feature importance csv
importances.sort_values(ascending=False).to_csv(
    os.path.join(DATA_DIR, 'feature_importance.csv'),
    header=['importance']
)
print("saved feature_importance.csv")

# grade default rates
grade_default.to_csv(os.path.join(DATA_DIR, 'grade_default_rates.csv'),
                     header=['default_rate'])
print("saved grade_default_rates.csv")

# home ownership default rates
homeDefault.to_csv(os.path.join(DATA_DIR, 'home_default_rates.csv'),
                    header=['default_rate'])
print("saved home_default_rates.csv")

# risk segments table
seg_summary.to_csv(os.path.join(DATA_DIR, 'risk_segments.csv'), index=False)
print("saved risk_segments.csv")


# =====================================================================
# DONE!
# =====================================================================
print_header("ANALYSIS COMPLETE")

total_plots = 11  # i counted them
print(f"""
All plots saved to: {IMAGE_DIR}/
Total plots: {total_plots}
Files:
  - default_distribution.png
  - numeric_distributions.png
  - correlation_heatmap.png
  - default_by_grade.png
  - default_by_home_ownership.png
  - default_by_loan_purpose.png
  - boxplots_by_default.png
  - roc_curves.png
  - confusion_matrices.png
  - feature_importance.png
  - risk_segmentation.png

Results:
  - {df.shape[0]} loans analyzed
  - Default rate: {defaultRate:.2%}
  - Best model: {bestModelName} (AUC = {bestAuc:.4f})
""")
