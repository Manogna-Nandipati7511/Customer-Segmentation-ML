import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Customer Segmentation", page_icon="🛍️", layout="wide")
st.title("🛍️ Customer Segmentation System")
st.caption("AI-powered customer analysis using K-Means clustering")

@st.cache_data
def create_sample_data():
    rng = np.random.default_rng(42)
    groups = [(25, 25, 25), (25, 75, 30), (75, 25, 45), (75, 75, 35)]
    rows = []
    customer_id = 1
    for income, spending, age in groups:
        for _ in range(30):
            rows.append({
                "CustomerID": customer_id,
                "Age": int(np.clip(rng.normal(age, 7), 18, 70)),
                "Annual Income (k$)": round(float(np.clip(rng.normal(income, 10), 10, 150)), 1),
                "Spending Score (1-100)": int(np.clip(rng.normal(spending, 10), 1, 100))
            })
            customer_id += 1
    return pd.DataFrame(rows)

st.sidebar.header("Project Controls")
uploaded_file = st.sidebar.file_uploader("Upload customer CSV", type=["csv"])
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

required = ["Annual Income (k$)", "Spending Score (1-100)"]
missing = [col for col in required if col not in df.columns]
if missing:
    st.error("CSV is missing required columns: " + ", ".join(missing))
    st.info("Required columns: Annual Income (k$), Spending Score (1-100)")
    st.stop()

df = df.copy()
for col in required:
    df[col] = pd.to_numeric(df[col], errors="coerce")
df = df.dropna(subset=required).reset_index(drop=True)
if len(df) < 2:
    st.error("Please provide at least two valid customer records.")
    st.stop()

st.sidebar.subheader("Machine Learning Settings")
n_clusters = st.sidebar.slider("Number of customer groups", 2, min(8, len(df)), min(4, len(df)))

scaler = StandardScaler()
scaled_features = scaler.fit_transform(df[required])
model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
df["Cluster"] = model.fit_predict(scaled_features)

c1, c2, c3 = st.columns(3)
c1.metric("Total customers", f"{len(df):,}")
c2.metric("Customer groups", n_clusters)
c3.metric("Average spending score", f"{df['Spending Score (1-100)'].mean():.1f}")

st.divider()
st.subheader("📊 Customer Segmentation Visualization")
fig, ax = plt.subplots(figsize=(10, 5))
scatter = ax.scatter(df[required[0]], df[required[1]], c=df["Cluster"],
                     cmap="viridis", s=75, alpha=0.85, edgecolors="white")
ax.set_xlabel("Annual Income (k$)")
ax.set_ylabel("Spending Score (1-100)")
ax.set_title("Customer groups identified by K-Means")
ax.grid(alpha=0.2)
fig.colorbar(scatter, ax=ax, label="Cluster")
st.pyplot(fig)
plt.close(fig)

st.subheader("📈 Customer Group Analysis")
summary = df.groupby("Cluster").agg(
    Number_of_Customers=("Cluster", "size"),
    Average_Income=(required[0], "mean"),
    Average_Spending_Score=(required[1], "mean")
).round(2)
st.dataframe(summary, use_container_width=True)

st.subheader("Customer Distribution")
fig2, ax2 = plt.subplots(figsize=(8, 4))
summary["Number_of_Customers"].plot(kind="bar", ax=ax2)
ax2.set_xlabel("Customer group")
ax2.set_ylabel("Number of customers")
ax2.set_title("Customers in each group")
ax2.tick_params(axis="x", rotation=0)
ax2.grid(axis="y", alpha=0.2)
st.pyplot(fig2)
plt.close(fig2)

st.subheader("👥 Customer Records")
st.dataframe(df, use_container_width=True)
st.download_button("⬇️ Download segmentation results",
                   data=df.to_csv(index=False).encode("utf-8"),
                   file_name="customer_segments.csv", mime="text/csv")
st.success("Machine Learning completed. Customers have been grouped using K-Means.")
st.caption("Cluster numbers are labels assigned by the algorithm, not a ranking.")
