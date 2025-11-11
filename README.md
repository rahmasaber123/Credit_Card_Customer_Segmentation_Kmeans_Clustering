#  Credit Card Customer Segmentation using K-Means Clustering  


## 📘 Overview  

This project performs **unsupervised customer segmentation** using **K-Means Clustering** on credit card usage data (`CC GENERAL.csv`).  
It identifies distinct behavioral patterns among customers to help financial institutions design better marketing strategies, credit offers, and loyalty programs.  

Key steps include:  
- Data cleaning and preprocessing  
- Exploratory data analysis (EDA)  
- Feature engineering (MonetaryValue, Frequency, PaymentBehavior, Tenure)  
- Clustering using K-Means  
- Insights and business recommendations  

---
```
## 🧩 Project Structure  

├── data/
│ └── CC GENERAL.csv
├── notebook.ipynb
├── clustering.py
├── README.md
└── requirements.txt
```
---

## ⚙️ Installation & Setup  

### 1️⃣ Clone the Repository  
```bash
git clone https://github.com/rahmasaber123/Credit_Card_Customer_Segmentation_Kmeans_Clustering.git
cd <https://github.com/rahmasaber123/Credit_Card_Customer_Segmentation_Kmeans_Clustering>
```
## Install Dependencies
```
pip install -r requirements.txt
```
#  Exploratory Data Analysis (EDA)

Histograms visualize feature distributions

Boxplots identify outliers

Correlation Heatmap reveals strong inter-feature relationships

### Insight: Many numerical features were highly correlated, suggesting dimensional overlap that could affect clustering.

# Data Cleaning & Preprocessing

Handled missing values: Replaced MINIMUM_PAYMENTS NaNs with median values

Removed outliers using IQR filtering

Scaled features with StandardScaler

Feature engineering to create composite metrics:

MonetaryValue: Sum of BALANCE, PURCHASES, ONEOFF_PURCHASES, INSTALLMENTS_PURCHASES, CASH_ADVANCE

Frequency: Average of purchase and cash advance frequencies

PaymentBehavior: Average of PAYMENTS, MINIMUM_PAYMENTS, PRC_FULL_PAYMENT

TENURE: Account duration in months

# Clustering with K-Means

Determined optimal number of clusters (k=4) using:

Elbow Method

Silhouette Score

Cluster	Size	Behavior Summary
0	282	Emerging Active Customers
1	199	New / Unstable Users
2	50	High-Value (VIP) Customers
3	602	Dormant Long-Term Customers
📈 Visualizations
3D Scatter Plot

Dimensions: MonetaryValue, Frequency, PaymentBehavior

Color/size: TENURE

Reveals tight clusters, high-value VIPs, and dormant long-term customers

Violin Plots

Show feature distributions per cluster

Highlight differences in MonetaryValue, Frequency, PaymentBehavior, and Tenure

#  Business Insights
Cluster Name	Profile Summary	Behavioral Insights	Recommended Actions
###  High-Value (VIP) Customers	High MonetaryValue, High Frequency, Strong PaymentBehavior	Top-tier, high-spending, highly engaged	Loyalty programs, personalized bundles, VIP support, early access offers
###  Emerging Active Customers	Medium MonetaryValue, Medium Frequency, Balanced PaymentBehavior	Growing segment with potential	Targeted promotions, incentives, education on products
###  New / Unstable Users	Low–Medium MonetaryValue, Medium Frequency, Weak PaymentBehavior	New or inconsistent users	Onboarding campaigns, payment nudges, encourage responsible usage
### Dormant Long-Term Customers	Low MonetaryValue, Low Frequency, Moderate PaymentBehavior	Inactive long-term users	Re-engagement campaigns, personalized offers, feedback collection

# Key Learnings

Preprocessing (outlier removal, scaling) improves clustering performance

Composite behavioral features help capture customer diversity effectively

K-Means provides clear segmentation for actionable insights

## 🚀 Next Steps

Experiment with PCA for dimensionality reduction

Test DBSCAN or Hierarchical clustering for comparison

Integrate customer churn prediction as a supervised learning extension

Deploy as a Streamlit dashboard for real-time monitoring and visualization



## 🏁 Results Summary

Cleaned and prepared dataset

Identified four distinct customer segments

Derived actionable business insights

Built a reusable clustering pipeline


## Author

ENG Rahma Saber Abbas
