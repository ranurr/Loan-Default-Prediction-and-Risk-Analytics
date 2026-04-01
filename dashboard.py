# dashboard.py
# streamlit dashboard for loan default prediction project
# run with: streamlit run dashboard.py

import os
import json
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# file paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
IMAGE_DIR = os.path.join(BASE_DIR, "images")


# helper functions to load stuff
def load_metrics():
    metricsFile = os.path.join(DATA_DIR, "metrics.json")
    with open(metricsFile, "r") as f:
        data = json.load(f)
    return data

def load_csv(filename):
    fp = os.path.join(DATA_DIR, filename)
    return pd.read_csv(fp)


# --- page config ---
st.set_page_config(
    page_title="Loan Default Prediction Dashboard",
    page_icon="",
    layout="wide"
)

# load all the data we need
metrics = load_metrics()
feature_importance_df = load_csv("feature_importance.csv")
grade_rates = load_csv("grade_default_rates.csv")
home_rates = load_csv("home_default_rates.csv")
risk_segments = load_csv("risk_segments.csv")

# fix column names - the csv files have weird first columns sometimes
if feature_importance_df.columns[0] == 'Unnamed: 0':
    feature_importance_df = feature_importance_df.rename(columns={'Unnamed: 0': 'feature'})
elif feature_importance_df.columns[0] != 'feature':
    feature_importance_df.columns = ['feature', 'importance']

if grade_rates.columns[0] == 'Unnamed: 0':
    grade_rates = grade_rates.rename(columns={'Unnamed: 0': 'grade'})
elif grade_rates.columns[0] != 'grade':
    grade_rates = grade_rates.rename(columns={grade_rates.columns[0]: 'grade'})

if home_rates.columns[0] == 'Unnamed: 0':
    home_rates = home_rates.rename(columns={'Unnamed: 0': 'home'})
elif home_rates.columns[0] != 'home':
    home_rates = home_rates.rename(columns={home_rates.columns[0]: 'home'})


# =====================================================
# SIDEBAR
# =====================================================
st.sidebar.title("Loan Default Prediction")
st.sidebar.markdown("---")
st.sidebar.markdown("### About This Project")
st.sidebar.markdown(
    """
    Analysis of **~50,000 Lending Club loans** to predict
    which borrowers will default on their loans.

    **What we did:**
    - Cleaned and explored the data
    - Built Logistic Regression & Random Forest models
    - Segmented borrowers into risk categories

    **Key Numbers:**
    """
)
# show some quick stats in sidebar
st.sidebar.metric("Total Loans", f"{metrics['total_loans']:,}")
st.sidebar.metric("Default Rate", f"{metrics['default_rate']:.2%}")
st.sidebar.metric("Best Model AUC", f"{metrics['best_auc']:.4f}")
st.sidebar.markdown("---")
st.sidebar.markdown("*Data: Lending Club loan dataset*")
st.sidebar.markdown("*Models: Logistic Regression, Random Forest*")


# =====================================================
# MAIN PAGE TITLE
# =====================================================
st.title("Loan Default Prediction Dashboard")
st.markdown("Analyzing loan data to predict defaults and segment borrower risk.")
st.markdown("---")


# =====================================================
# ROW 1: KEY METRIC CARDS
# =====================================================
st.header("Key Metrics")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        label="Total Loans Analyzed",
        value=f"{metrics['total_loans']:,}"
    )

with col2:
    st.metric(
        label="Overall Default Rate",
        value=f"{metrics['default_rate']:.2%}"
    )

with col3:
    bestModel = metrics.get('best_model', 'Random Forest')
    bestAuc = metrics.get('best_auc', max(metrics['lr_auc'], metrics['rf_auc']))
    st.metric(
        label="Best Model AUC ({})".format(bestModel),
        value=f"{bestAuc:.4f}"
    )

with col4:
    avgAmount = metrics['avg_loan_amount']
    st.metric(
        label="Avg Loan Amount",
        value="${:,.0f}".format(avgAmount)
    )

st.markdown("---")


# =====================================================
# ROW 2: DEFAULT DISTRIBUTION + CORRELATION HEATMAP
# =====================================================
st.header("Data Exploration")

row2_col1, row2_col2 = st.columns(2)

with row2_col1:
    st.subheader("Default Distribution")
    distImg = os.path.join(IMAGE_DIR, "default_distribution.png")
    if os.path.exists(distImg):
        st.image(distImg, use_container_width=True)
    else:
        st.warning("default_distribution.png not found - run the analysis script first")

with row2_col2:
    st.subheader("Correlation Heatmap")
    heatmapImg = os.path.join(IMAGE_DIR, "correlation_heatmap.png")
    if os.path.exists(heatmapImg):
        st.image(heatmapImg, use_container_width=True)
    else:
        st.warning("correlation_heatmap.png not found")

st.markdown("---")


# =====================================================
# ROW 3: DEFAULT RATE BY GRADE (interactive plotly)
# =====================================================
st.header("Default Rate by Loan Grade")

# make an interactive bar chart with plotly
gradeChart = px.bar(
    grade_rates,
    x='grade',
    y='default_rate',
    title='Default Rate by Loan Grade',
    color='default_rate',
    color_continuous_scale='RdYlGn_r',
    labels={'default_rate': 'Default Rate', 'grade': 'Loan Grade'}
)
gradeChart.update_layout(
    xaxis_title="Loan Grade",
    yaxis_title="Default Rate",
    yaxis_tickformat='.1%',
    height=450,
    showlegend=False
)
# add text labels on bars
gradeChart.update_traces(
    text=[f"{r:.1%}" for r in grade_rates['default_rate']],
    textposition='outside'
)
st.plotly_chart(gradeChart, use_container_width=True)

st.markdown("---")


# =====================================================
# ROW 4: ROC CURVES + CONFUSION MATRICES
# =====================================================
st.header("Model Performance")

row4_col1, row4_col2 = st.columns(2)

with row4_col1:
    st.subheader("ROC Curves")
    rocImg = os.path.join(IMAGE_DIR, "roc_curves.png")
    if os.path.exists(rocImg):
        st.image(rocImg, use_container_width=True)
    else:
        st.warning("roc_curves.png not found")

with row4_col2:
    st.subheader("Confusion Matrices")
    cmImg = os.path.join(IMAGE_DIR, "confusion_matrices.png")
    if os.path.exists(cmImg):
        st.image(cmImg, use_container_width=True)
    else:
        st.warning("confusion_matrices.png not found")

# model comparison table underneath
st.subheader("Model Comparison")
compData = {
    'Metric': ['AUC-ROC', 'Accuracy', 'Precision', 'Recall'],
    'Logistic Regression': [
        f"{metrics['lr_auc']:.4f}",
        f"{metrics['lr_accuracy']:.4f}",
        f"{metrics['lr_precision']:.4f}",
        f"{metrics['lr_recall']:.4f}",
    ],
    'Random Forest': [
        f"{metrics['rf_auc']:.4f}",
        f"{metrics['rf_accuracy']:.4f}",
        f"{metrics['rf_precision']:.4f}",
        f"{metrics['rf_recall']:.4f}",
    ]
}
compDf = pd.DataFrame(compData)
st.dataframe(compDf, use_container_width=True, hide_index=True)

bestModelName = metrics.get('best_model', 'Random Forest')
bestAucVal = metrics.get('best_auc', max(metrics['lr_auc'], metrics['rf_auc']))
st.success(f"Best model: **{bestModelName}** with AUC = {bestAucVal:.4f}")

st.markdown("---")


# =====================================================
# ROW 5: FEATURE IMPORTANCE (interactive plotly)
# =====================================================
st.header("Feature Importance (Random Forest)")

# let user pick how many features to show
numFeatures = st.slider("Number of features to display:", min_value=5, max_value=30, value=15)

topFeatures = feature_importance_df.nlargest(numFeatures, 'importance')
topFeatures_sorted = topFeatures.sort_values('importance', ascending=True)

fiChart = px.bar(
    topFeatures_sorted,
    x='importance',
    y='feature',
    orientation='h',
    title=f'Top {numFeatures} Most Important Features',
    color='importance',
    color_continuous_scale='Greens'
)
fiChart.update_layout(
    height=max(400, numFeatures * 28),
    yaxis_title="Feature",
    xaxis_title="Importance Score",
    showlegend=False
)
st.plotly_chart(fiChart, use_container_width=True)

# also show the raw table if they want
# TODO: maybe add a download button for this
with st.expander("View full feature importance table"):
    displayDf = feature_importance_df.sort_values('importance', ascending=False).reset_index(drop=True)
    displayDf.index = displayDf.index + 1  # start from 1 not 0
    st.dataframe(displayDf, use_container_width=True)

st.markdown("---")


# =====================================================
# ROW 6: RISK SEGMENTATION
# =====================================================
st.header("Risk Segmentation")

row6_col1, row6_col2 = st.columns([1, 1])

with row6_col1:
    st.subheader("Segment Summary")
    st.dataframe(risk_segments, use_container_width=True, hide_index=True)

    st.info(
        "Risk segments based on Random Forest predicted default probability. "
        "Low Risk: 0-30%, Medium Risk: 30-60%, High Risk: 60-100%."
    )

with row6_col2:
    st.subheader("Loans by Risk Segment")

    # handle the default_rate column - might be string with %
    segData = risk_segments.copy()
    if segData['default_rate'].dtype == object:
        segData['default_rate_num'] = segData['default_rate'].str.rstrip('%').astype(float) / 100
    else:
        segData['default_rate_num'] = segData['default_rate']

    segChart = px.bar(
        segData,
        x='risk_segment',
        y='num_loans',
        color='risk_segment',
        title='Number of Loans per Risk Segment',
        color_discrete_map={
            'Low Risk': '#2ecc71',
            'Medium Risk': '#f39c12',
            'High Risk': '#e74c3c'
        }
    )
    segChart.update_layout(
        showlegend=False,
        xaxis_title="Risk Segment",
        yaxis_title="Number of Loans"
    )
    st.plotly_chart(segChart, use_container_width=True)

# also show the risk segmentation image
segImg = os.path.join(IMAGE_DIR, "risk_segmentation.png")
if os.path.exists(segImg):
    st.subheader("Default Rate by Risk Segment")
    st.image(segImg, use_container_width=True)

st.markdown("---")


# =====================================================
# FOOTER
# =====================================================
st.markdown(
    """
    <div style='text-align: center; color: gray; padding: 20px;'>
        <p>Loan Default Prediction - Data Science Portfolio Project</p>
        <p>Data: Lending Club (~50k loans) | Models: Logistic Regression, Random Forest</p>
        <p>Built with Python, scikit-learn, Streamlit, and Plotly</p>
    </div>
    """,
    unsafe_allow_html=True
)
