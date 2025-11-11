

import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from mpl_toolkits.mplot3d import Axes3D

# Streamlit page config
st.set_page_config(page_title="Credit Card Customer Segmentation", layout="wide")

# Title
st.title("💳 Credit Card Customer Segmentation App")

st.markdown("""
This app performs **customer segmentation** using **K-Means Clustering** on credit card usage data.  
Upload your own CSV or use the default dataset to explore clustering and insights.
""")

# Sidebar for file upload
uploaded_file = st.sidebar.file_uploader("Upload your CSV file", type=["csv"])
use_default = False
if uploaded_file is None:
    use_default = st.sidebar.checkbox("Use default CC GENERAL dataset")
    if use_default:
        uploaded_file = "data/CC GENERAL.csv"

# Load data
if uploaded_file:
    data = pd.read_csv(uploaded_file)
    st.subheader("Raw Data")
    st.dataframe(data.head())

    # Data preprocessing
    st.subheader("Preprocessing")
    data['MINIMUM_PAYMENTS'] = data['MINIMUM_PAYMENTS'].fillna(data['MINIMUM_PAYMENTS'].median())
    
    cols = ['BALANCE', 'BALANCE_FREQUENCY', 'PURCHASES', 'ONEOFF_PURCHASES', 'INSTALLMENTS_PURCHASES',
            'CASH_ADVANCE', 'PURCHASES_FREQUENCY', 'ONEOFF_PURCHASES_FREQUENCY',
            'PURCHASES_INSTALLMENTS_FREQUENCY', 'CASH_ADVANCE_FREQUENCY',
            'CASH_ADVANCE_TRX', 'PURCHASES_TRX', 'CREDIT_LIMIT', 'PRC_FULL_PAYMENT', 'MINIMUM_PAYMENTS']
    
    # Remove outliers
    for col in cols:
        Q1 = data[col].quantile(0.25)
        Q3 = data[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5*IQR
        upper_bound = Q3 + 1.5*IQR
        data = data[(data[col] >= lower_bound) & (data[col] <= upper_bound)]

    # Feature Engineering
    aggregated_data = (
        data.groupby("CUST_ID", as_index=False)
        .agg({
            "BALANCE": "sum",
            "PURCHASES": "sum",
            "ONEOFF_PURCHASES": "sum",
            "INSTALLMENTS_PURCHASES": "sum",
            "CASH_ADVANCE": "sum",
            "CREDIT_LIMIT": "mean",
            "BALANCE_FREQUENCY": "mean",
            "PURCHASES_FREQUENCY": "mean",
            "ONEOFF_PURCHASES_FREQUENCY": "mean",
            "PURCHASES_INSTALLMENTS_FREQUENCY": "mean",
            "CASH_ADVANCE_FREQUENCY": "mean",
            "CASH_ADVANCE_TRX": "sum",
            "PURCHASES_TRX": "sum",
            "PAYMENTS": "mean",
            "MINIMUM_PAYMENTS": "mean",
            "PRC_FULL_PAYMENT": "mean",
            "TENURE": "max"
        })
    )

    aggregated_data["MonetaryValue"] = aggregated_data[["BALANCE", "PURCHASES", "ONEOFF_PURCHASES",
                                                        "INSTALLMENTS_PURCHASES", "CASH_ADVANCE"]].sum(axis=1)
    aggregated_data["Frequency"] = aggregated_data[["BALANCE_FREQUENCY", "PURCHASES_FREQUENCY", 
                                                     "ONEOFF_PURCHASES_FREQUENCY", "PURCHASES_INSTALLMENTS_FREQUENCY", 
                                                     "CASH_ADVANCE_FREQUENCY"]].mean(axis=1)
    aggregated_data["PaymentBehavior"] = aggregated_data[["PAYMENTS", "MINIMUM_PAYMENTS", "PRC_FULL_PAYMENT"]].mean(axis=1)
    
    features = ["MonetaryValue", "Frequency", "PaymentBehavior", "TENURE"]
    scaled_data = StandardScaler().fit_transform(aggregated_data[features])
    scaled_df = pd.DataFrame(scaled_data, columns=features)

    # Clustering
    st.subheader("K-Means Clustering")
    k = st.slider("Select number of clusters (k)", 2, 10, 4)
    kmeans = KMeans(n_clusters=k, random_state=42)
    clusters = kmeans.fit_predict(scaled_df)
    scaled_df['Cluster'] = clusters
    aggregated_data['Cluster'] = clusters

    st.write(f"Cluster distribution for k={k}:")
    st.dataframe(aggregated_data['Cluster'].value_counts())

    # 3D Scatter Plot
    st.subheader("3D Scatter Plot")
    fig = plt.figure(figsize=(10,8))
    ax = fig.add_subplot(111, projection='3d')
    scatter = ax.scatter(
        scaled_df["MonetaryValue"], scaled_df["Frequency"], scaled_df["PaymentBehavior"],
        c=scaled_df["Cluster"], cmap="viridis", s=50, alpha=0.8
    )
    ax.set_xlabel("MonetaryValue")
    ax.set_ylabel("Frequency")
    ax.set_zlabel("PaymentBehavior")
    ax.set_title("Customer Segmentation Clusters")
    st.pyplot(fig)

    # Cluster Insights
    st.subheader("Cluster Insights")
    cluster_names = {
        0: "Emerging Active Customers",
        1: "New / Unstable Users",
        2: "High-Value (VIP) Customers",
        3: "Dormant Long-Term Customers"
    }
    aggregated_data["Cluster_Name"] = aggregated_data["Cluster"].map(lambda x: cluster_names.get(x, f"Cluster {x}"))
    st.dataframe(aggregated_data[["CUST_ID", "Cluster", "Cluster_Name"]].head(10))

else:
    st.warning("Please upload a CSV file or select the default dataset to continue.")
