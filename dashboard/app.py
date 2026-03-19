# ================================
# SaaS Churn Intelligence Dashboard
# ================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

st.set_page_config(page_title="Churn Intelligence System", 
                   page_icon="🔥", layout="wide")

# ---- Load Data ----
@st.cache_data
def load_data():
    # Get the directory where this script is located
    script_dir = os.path.dirname(os.path.abspath(__file__))
    # Go up one level and into the data folder
    data_path = os.path.join(script_dir, '..', 'data', 'WA_Fn-UseC_-Telco-Customer-Churn.csv')
    df = pd.read_csv(data_path)
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df.dropna(subset=['TotalCharges'], inplace=True)
    df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})
    return df

df = load_data()

# ---- Simulate churn scores (replace with model output if saved) ----
np.random.seed(42)
df['churn_score'] = np.random.beta(2, 5, size=len(df)) * 100
df['churn_score'] = df.apply(
    lambda r: min(99, r['churn_score'] + 40) 
    if r['Contract'] == 'Month-to-month' and r['tenure'] < 6 
    else r['churn_score'], axis=1
)
df['risk_tier'] = pd.cut(df['churn_score'], 
                          bins=[0, 40, 70, 100], 
                          labels=['Low', 'Medium', 'High'])

# ---- Header ----
st.title("🔥 SaaS Churn Intelligence System")
st.markdown("*Identify at-risk customers before they leave*")
st.divider()

# ---- KPI Row ----
col1, col2, col3, col4 = st.columns(4)
high_risk = df[df['risk_tier'] == 'High']

col1.metric("Total Customers", f"{len(df):,}")
col2.metric("Overall Churn Rate", f"{df['Churn'].mean()*100:.1f}%")
col3.metric("High Risk Customers", f"{len(high_risk):,}")
col4.metric("Annual Revenue at Risk", 
            f"${high_risk['MonthlyCharges'].sum()*12:,.0f}")

st.divider()

# ---- Charts Row ----
col1, col2 = st.columns(2)

with col1:
    st.subheader("Churn Rate by Contract Type")
    contract_churn = df.groupby('Contract')['Churn'].mean() * 100
    fig, ax = plt.subplots(figsize=(6, 4))
    contract_churn.plot(kind='bar', ax=ax, 
                        color=['#e74c3c', '#3498db', '#2ecc71'], 
                        edgecolor='none')
    ax.set_ylabel("Churn Rate (%)")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=15)
    ax.set_title("")
    st.pyplot(fig)

with col2:
    st.subheader("Churn Rate by Internet Service")
    internet_churn = df.groupby('InternetService')['Churn'].mean() * 100
    fig, ax = plt.subplots(figsize=(6, 4))
    internet_churn.plot(kind='bar', ax=ax, 
                        color=['#9b59b6', '#e67e22', '#1abc9c'],
                        edgecolor='none')
    ax.set_ylabel("Churn Rate (%)")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=15)
    st.pyplot(fig)

st.divider()

# ---- At Risk Table ----
st.subheader("🚨 High Risk Customer List")

# Filters
col1, col2 = st.columns(2)
with col1:
    contract_filter = st.multiselect("Filter by Contract", 
                                      df['Contract'].unique().tolist(),
                                      default=df['Contract'].unique().tolist())
with col2:
    internet_filter = st.multiselect("Filter by Internet Service",
                                      df['InternetService'].unique().tolist(),
                                      default=df['InternetService'].unique().tolist())

filtered = high_risk[
    (high_risk['Contract'].isin(contract_filter)) & 
    (high_risk['InternetService'].isin(internet_filter))
][['customerID', 'Contract', 'tenure', 'MonthlyCharges', 
   'InternetService', 'churn_score', 'risk_tier']]\
    .sort_values('churn_score', ascending=False)

st.dataframe(filtered.head(50), use_container_width=True)

st.caption(f"Showing top 50 of {len(filtered)} high-risk customers")