
# ================================================================
# PROJECT: RFM AND COHORT ANALYSIS SYSTEM
# Customer Segmentation and Retention Analysis
# ================================================================

# 1. IMPORT REQUIRED LIBRARIES

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

warnings.filterwarnings("ignore")
sns.set_style("whitegrid")

print("=" * 70)
print("       RFM AND COHORT ANALYSIS SYSTEM")
print("   CUSTOMER SEGMENTATION AND RETENTION ANALYSIS")
print("=" * 70)


# 2. LOAD DATASET

df = pd.read_excel("Online_Retail.xlsx")

print("\nDATASET LOADED SUCCESSFULLY")
print("\nFirst Five Records:")
print(df.head())

print("\nDataset Shape:", df.shape)


# 3. DATA PREPROCESSING

print("\nPERFORMING DATA PREPROCESSING...")

# Remove missing customer IDs
df.dropna(subset=["CustomerID"], inplace=True)

# Remove cancelled invoices
df = df[
    ~df["InvoiceNo"].astype(str).str.startswith("C")
]

# Remove invalid quantity and price values
df = df[
    (df["Quantity"] > 0) &
    (df["UnitPrice"] > 0)
]

# Convert date column
df["InvoiceDate"] = pd.to_datetime(
    df["InvoiceDate"]
)

# Calculate transaction amount
df["TotalAmount"] = (
    df["Quantity"] * df["UnitPrice"]
)

# Convert customer ID
df["CustomerID"] = df["CustomerID"].astype(int)

print("Data Cleaning Completed!")
print("Total Transactions:", len(df))
print("Total Customers:", df["CustomerID"].nunique())


# 4. RFM ANALYSIS

print("\nCALCULATING RFM VALUES...")

# Reference date for recency calculation
analysis_date = (
    df["InvoiceDate"].max() +
    pd.Timedelta(days=1)
)

# Calculate Recency, Frequency and Monetary
rfm = df.groupby("CustomerID").agg({

    "InvoiceDate": lambda x:
        (analysis_date - x.max()).days,

    "InvoiceNo": "nunique",

    "TotalAmount": "sum"

})

# Rename columns
rfm.rename(columns={

    "InvoiceDate": "Recency",
    "InvoiceNo": "Frequency",
    "TotalAmount": "Monetary"

}, inplace=True)

print("\nRFM ANALYSIS RESULTS")
print(rfm.head(10))


# 5. RFM SCORING

print("\nGENERATING RFM SCORES...")

# Recency score: lower recency gets higher score
rfm["R_Score"] = pd.qcut(
    rfm["Recency"].rank(method="first"),
    5,
    labels=[5, 4, 3, 2, 1]
).astype(int)

# Frequency score: higher frequency gets higher score
rfm["F_Score"] = pd.qcut(
    rfm["Frequency"].rank(method="first"),
    5,
    labels=[1, 2, 3, 4, 5]
).astype(int)

# Monetary score: higher spending gets higher score
rfm["M_Score"] = pd.qcut(
    rfm["Monetary"].rank(method="first"),
    5,
    labels=[1, 2, 3, 4, 5]
).astype(int)

# Calculate total RFM score
rfm["RFM_Score"] = (
    rfm["R_Score"] +
    rfm["F_Score"] +
    rfm["M_Score"]
)

print("\nRFM SCORES GENERATED SUCCESSFULLY")
print(rfm.head(10))


# 6. CUSTOMER SEGMENTATION

def customer_segment(row):

    if row["RFM_Score"] >= 13:
        return "Champions"

    elif row["R_Score"] >= 4 and row["F_Score"] >= 3:
        return "Loyal Customers"

    elif row["R_Score"] >= 4:
        return "Recent Customers"

    elif row["R_Score"] <= 2 and row["F_Score"] >= 3:
        return "At Risk"

    elif row["RFM_Score"] <= 6:
        return "Lost Customers"

    else:
        return "Potential Customers"


rfm["Customer_Segment"] = rfm.apply(
    customer_segment,
    axis=1
)

print("\nCUSTOMER SEGMENTATION COMPLETED")

print(rfm["Customer_Segment"].value_counts())


# 7. CUSTOMER SEGMENT SUMMARY

segment_summary = rfm.groupby(
    "Customer_Segment"
).agg({

    "Recency": "mean",
    "Frequency": "mean",
    "Monetary": "mean"

}).round(2)

print("\nCUSTOMER SEGMENT SUMMARY")
print(segment_summary)


# 8. CUSTOMER SEGMENT DISTRIBUTION

plt.figure(figsize=(12, 6))

segment_counts = rfm[
    "Customer_Segment"
].value_counts()

sns.barplot(
    x=segment_counts.index,
    y=segment_counts.values,
    hue=segment_counts.index,
    palette="viridis",
    legend=False
)

plt.title(
    "Customer Segmentation Using RFM Analysis",
    fontsize=16
)

plt.xlabel("Customer Segments")
plt.ylabel("Number of Customers")
plt.xticks(rotation=30)
plt.tight_layout()
plt.show()


# 9. RFM SCORE DISTRIBUTION

plt.figure(figsize=(10, 5))

sns.histplot(
    rfm["RFM_Score"],
    bins=15,
    kde=True,
    color="purple"
)

plt.title("Distribution of RFM Scores")
plt.xlabel("RFM Score")
plt.ylabel("Number of Customers")

plt.tight_layout()
plt.show()


# 10. RECENCY, FREQUENCY AND MONETARY ANALYSIS

fig, axes = plt.subplots(1, 3, figsize=(17, 5))

sns.histplot(
    rfm["Recency"],
    bins=20,
    kde=True,
    ax=axes[0]
)

axes[0].set_title("Recency Distribution")

sns.histplot(
    rfm["Frequency"],
    bins=20,
    kde=True,
    ax=axes[1]
)

axes[1].set_title("Frequency Distribution")

sns.histplot(
    rfm["Monetary"],
    bins=20,
    kde=True,
    ax=axes[2]
)

axes[2].set_title("Monetary Distribution")

plt.tight_layout()
plt.show()


# 11. MONETARY VALUE BY CUSTOMER SEGMENT

plt.figure(figsize=(12, 6))

sns.boxplot(
    data=rfm,
    x="Customer_Segment",
    y="Monetary",
    hue="Customer_Segment",
    palette="Set2",
    legend=False
)

plt.title("Monetary Value by Customer Segment")
plt.xlabel("Customer Segment")
plt.ylabel("Total Purchase Value")
plt.xticks(rotation=30)

plt.tight_layout()
plt.show()


# 12. COHORT ANALYSIS

print("\nPERFORMING COHORT ANALYSIS...")

# Extract invoice month
df["InvoiceMonth"] = (
    df["InvoiceDate"].dt.to_period("M")
)

# Identify first purchase month for every customer
df["CohortMonth"] = df.groupby(
    "CustomerID"
)["InvoiceDate"].transform(
    "min"
).dt.to_period("M")

# Calculate cohort index
df["CohortIndex"] = (

    (df["InvoiceMonth"].dt.year -
     df["CohortMonth"].dt.year) * 12

    +

    (df["InvoiceMonth"].dt.month -
     df["CohortMonth"].dt.month)

    + 1
)

print("\nCOHORT INFORMATION")
print(
    df[[
        "CustomerID",
        "InvoiceMonth",
        "CohortMonth",
        "CohortIndex"
    ]].head(10)
)


# 13. CREATE COHORT RETENTION TABLE

cohort_data = df.groupby(
    ["CohortMonth", "CohortIndex"]
)["CustomerID"].nunique().reset_index()

cohort_counts = cohort_data.pivot(
    index="CohortMonth",
    columns="CohortIndex",
    values="CustomerID"
)

# Calculate original cohort sizes
cohort_sizes = cohort_counts.iloc[:, 0]

# Calculate retention percentage
retention = cohort_counts.divide(
    cohort_sizes,
    axis=0
) * 100

print("\nCOHORT RETENTION TABLE")
print(retention.round(2))


# 14. COHORT RETENTION HEATMAP

plt.figure(figsize=(15, 8))

sns.heatmap(
    retention,
    annot=True,
    fmt=".1f",
    cmap="YlGnBu",
    linewidths=0.5
)

plt.title(
    "Customer Cohort Retention Analysis",
    fontsize=16
)

plt.xlabel("Months Since First Purchase")
plt.ylabel("Customer Acquisition Month")

plt.tight_layout()
plt.show()


# 15. MONTHLY CUSTOMER ACQUISITION

cohort_sizes_df = df.groupby(
    "CohortMonth"
)["CustomerID"].nunique()

plt.figure(figsize=(12, 6))

cohort_sizes_df.plot(
    kind="bar",
    color="steelblue"
)

plt.title("Monthly Customer Acquisition")
plt.xlabel("Cohort Month")
plt.ylabel("Number of New Customers")

plt.xticks(rotation=45)
plt.tight_layout()
plt.show()


# 16. MONTHLY REVENUE ANALYSIS

monthly_revenue = df.groupby(
    "InvoiceMonth"
)["TotalAmount"].sum()

plt.figure(figsize=(13, 6))

monthly_revenue.plot(
    marker="o",
    linewidth=2,
    color="green"
)

plt.title("Monthly Revenue Analysis")
plt.xlabel("Month")
plt.ylabel("Total Revenue")

plt.xticks(rotation=45)
plt.tight_layout()
plt.show()


# 17. TOP 10 VALUABLE CUSTOMERS

top_customers = rfm.sort_values(
    by="Monetary",
    ascending=False
).head(10)

print("\nTOP 10 VALUABLE CUSTOMERS")

print(
    top_customers[[
        "Recency",
        "Frequency",
        "Monetary",
        "RFM_Score",
        "Customer_Segment"
    ]]
)


# 18. REVENUE CONTRIBUTION BY SEGMENT

segment_revenue = rfm.groupby(
    "Customer_Segment"
)["Monetary"].sum().sort_values(
    ascending=False
)

plt.figure(figsize=(11, 6))

segment_revenue.plot(
    kind="bar",
    color="orange"
)

plt.title("Revenue Contribution by Customer Segment")
plt.xlabel("Customer Segment")
plt.ylabel("Total Revenue")

plt.xticks(rotation=30)
plt.tight_layout()
plt.show()


# 19. CUSTOMER FREQUENCY VS MONETARY ANALYSIS

plt.figure(figsize=(10, 6))

sns.scatterplot(
    data=rfm,
    x="Frequency",
    y="Monetary",
    hue="Customer_Segment",
    palette="tab10",
    alpha=0.7
)

plt.title("Customer Frequency vs Monetary Value")
plt.xlabel("Purchase Frequency")
plt.ylabel("Total Monetary Value")

plt.tight_layout()
plt.show()


# 20. BUSINESS INSIGHTS

print("\n" + "=" * 70)
print("                  BUSINESS INSIGHTS")
print("=" * 70)

print("\nTotal Customers:",
      rfm.shape[0])

print("Total Transactions:",
      len(df))

print("Total Revenue:",
      round(df["TotalAmount"].sum(), 2))

print("\nCustomer Segment Counts:")

print(rfm["Customer_Segment"].value_counts())

print("\nHighest Revenue Customer Segment:")

print(segment_revenue.idxmax())

print("\nAverage Customer Monetary Value:")

print(round(rfm["Monetary"].mean(), 2))

print("\nAverage Purchase Frequency:")

print(round(rfm["Frequency"].mean(), 2))


# 21. EXPORT RESULTS TO CSV FILES

rfm.to_csv(
    "RFM_Customer_Segmentation.csv"
)

retention.to_csv(
    "Cohort_Retention_Analysis.csv"
)

segment_summary.to_csv(
    "Customer_Segment_Summary.csv"
)

top_customers.to_csv(
    "Top_10_Customers.csv"
)

monthly_revenue.to_csv(
    "Monthly_Revenue_Analysis.csv"
)


# 22. FINAL PROJECT SUMMARY

print("\n" + "=" * 70)

print("          PROJECT EXECUTION COMPLETED")

print("=" * 70)

print("\nGENERATED OUTPUT FILES:")

print("1. RFM_Customer_Segmentation.csv")
print("2. Cohort_Retention_Analysis.csv")
print("3. Customer_Segment_Summary.csv")
print("4. Top_10_Customers.csv")
print("5. Monthly_Revenue_Analysis.csv")

print("\nALL ANALYSIS AND VISUALIZATIONS COMPLETED!")

print("=" * 70)
