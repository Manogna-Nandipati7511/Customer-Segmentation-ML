
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score


st.set_page_config(
    page_title="Customer Segmentation",
    page_icon="🛍️",
    layout="wide"
)

st.title("🛍️ Customer Segmentation System")
st.caption("AI-powered customer analysis using K-Means clustering")


# Generate sample data when no CSV is uploaded
@st.cache_data
def create_sample_data():
    rng = np.random.default_rng(42)

    groups = [
        (25, 25, 25),
        (25, 75, 30),
        (75, 25, 45),
        (75, 75, 35)
    ]

    rows = []
    customer_id = 1

    for income, spending, age in groups:
        for _ in range(30):
            rows.append({
                "Customer_ID": customer_id,
                "Age": int(np.clip(rng.normal(age, 7), 18, 70)),
                "Annual_Income": round(
                    float(np.clip(rng.normal(income, 10), 10, 150)), 1
                ),
                "Spending_Score": int(
                    np.clip(rng.normal(spending, 10), 1, 100)
                )
            })
            customer_id += 1

    return pd.DataFrame(rows)


# Sidebar
st.sidebar.header("Project Controls")

uploaded_file = st.sidebar.file_uploader(
    "Upload customer CSV",
    type=["csv"]
)

if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)
        st.sidebar.success("CSV uploaded successfully")
    except Exception as exc:
        st.error(f"Could not read CSV: {exc}")
        st.stop()
else:
    df = create_sample_data()
    st.sidebar.info("Using generated sample customer data")


# Support different CSV column names
column_mapping = {
    "Customer_ID": "Customer_ID",
    "CustomerID": "Customer_ID",
    "Customer_Name": "Customer_Name",
    "Customer Name": "Customer_Name",
    "Annual_Income_Lakhs": "Annual_Income",
    "Annual Income (k$)": "Annual_Income",
    "Annual_Income": "Annual_Income",
    "Spending_Score": "Spending_Score",
    "Spending Score (1-100)": "Spending_Score",
    "Purchases_Per_Year": "Purchases_Per_Year",
    "Purchases Per Year": "Purchases_Per_Year"
}

df = df.rename(columns=column_mapping)


# Required columns
required = ["Annual_Income", "Spending_Score"]

missing = [col for col in required if col not in df.columns]

if missing:
    st.error(
        "CSV is missing required columns: "
        + ", ".join(missing)
    )
    st.info(
        "Required data: Annual income and Spending score."
    )
    st.stop()


# Select available machine learning features
possible_features = [
    "Age",
    "Annual_Income",
    "Spending_Score",
    "Purchases_Per_Year"
]

features = [
    col for col in possible_features
    if col in df.columns
]

# Convert selected features into numerical values
for col in features:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.dropna(subset=features).reset_index(drop=True)

if len(df) < 2:
    st.error("Please provide at least two valid customer records.")
    st.stop()


# Machine Learning settings
st.sidebar.subheader("Machine Learning Settings")

n_clusters = st.sidebar.slider(
    "Number of customer groups",
    min_value=2,
    max_value=min(8, len(df)),
    value=min(4, len(df))
)


# Feature scaling
scaler = StandardScaler()
scaled_features = scaler.fit_transform(df[features])


# K-Means clustering
model = KMeans(
    n_clusters=n_clusters,
    random_state=42,
    n_init=10
)

df["Cluster"] = model.fit_predict(scaled_features)


# Assign readable segment names based on spending score
cluster_order = (
    df.groupby("Cluster")["Spending_Score"]
    .mean()
    .sort_values()
    .index
)

segment_names = [
    "Low Spending",
    "Moderate Spending",
    "High Spending",
    "Very High Spending"
]

name_mapping = {
    cluster: segment_names[
        min(i, len(segment_names) - 1)
    ]
    for i, cluster in enumerate(cluster_order)
}

df["Customer_Segment"] = df["Cluster"].map(name_mapping)


# Dashboard metrics
c1, c2, c3 = st.columns(3)

c1.metric("Total Customers", f"{len(df):,}")
c2.metric("Customer Groups", n_clusters)

c3.metric(
    "Average Spending Score",
    f"{df['Spending_Score'].mean():.1f}"
)


# Silhouette score
if n_clusters < len(df):
    score = silhouette_score(scaled_features, df["Cluster"])
    st.metric("Silhouette Score", f"{score:.3f}")


st.divider()


# Customer segmentation visualization
st.subheader("📊 Customer Segmentation Visualization")

fig, ax = plt.subplots(figsize=(10, 5))

scatter = ax.scatter(
    df["Annual_Income"],
    df["Spending_Score"],
    c=df["Cluster"],
    cmap="viridis",
    s=65,
    alpha=0.85,
    edgecolors="white"
)

ax.set_xlabel("Annual Income")
ax.set_ylabel("Spending Score")
ax.set_title("Customer Groups Identified by K-Means")
ax.grid(alpha=0.2)

fig.colorbar(scatter, ax=ax, label="Cluster")

st.pyplot(fig)
plt.close(fig)


# Customer group analysis
st.subheader("📈 Customer Group Analysis")

summary = df.groupby("Customer_Segment").agg(
    Number_of_Customers=("Cluster", "size"),
    Average_Income=("Annual_Income", "mean"),
    Average_Spending_Score=("Spending_Score", "mean")
).round(2)

st.dataframe(summary, use_container_width=True)


# Customer distribution
st.subheader("Customer Distribution")

fig2, ax2 = plt.subplots(figsize=(8, 4))

summary["Number_of_Customers"].plot(
    kind="bar",
    ax=ax2
)

ax2.set_xlabel("Customer Segment")
ax2.set_ylabel("Number of Customers")
ax2.set_title("Customers in Each Segment")
ax2.tick_params(axis="x", rotation=0)
ax2.grid(axis="y", alpha=0.2)

st.pyplot(fig2)
plt.close(fig2)


# Customer records
st.subheader("👥 Customer Records")

st.dataframe(
    df,
    use_container_width=True
)


# Download results
csv_data = df.to_csv(index=False).encode("utf-8")

st.download_button(
    "⬇️ Download Segmentation Results",
    data=csv_data,
    file_name="customer_segments.csv",
    mime="text/csv"
)

st.success(
    "Machine Learning completed! "
    "Customers have been grouped using K-Means."
)

st.caption(
    "Cluster numbers are algorithm-generated labels. "
    "Segment names are assigned based on average spending score."
)
