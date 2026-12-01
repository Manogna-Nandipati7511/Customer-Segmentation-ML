# Customer Segmentation System

A beginner-friendly Machine Learning project that groups customers using K-Means clustering.

## Features
- Automatically generated sample customer data (no download needed).
- Upload your own CSV file.
- K-Means customer grouping.
- Scatter plot and customer group statistics.
- Customer records table.
- Download results as CSV.

## Run on Windows
1. Extract this ZIP file.
2. Open the extracted `Customer_Segmentation` folder in VS Code.
3. Open the VS Code terminal.
4. Install libraries:

   `python -m pip install -r requirements.txt`

5. Run the application:

   `python -m streamlit run app.py`

6. Open the local URL shown in the terminal (usually http://localhost:8501).

You can also double-click `run_windows.bat` after extracting the folder.

## Uploading your own CSV
Your CSV must contain these exact columns:
- `Annual Income (k$)`
- `Spending Score (1-100)`

`CustomerID` and `Age` are optional. The model uses annual income and spending score.

## How the ML works
1. The app reads customer income and spending score.
2. StandardScaler scales both features.
3. K-Means assigns each customer to a cluster.
4. The app visualizes the clusters and calculates group summaries.

Cluster IDs (0, 1, ...) are algorithm labels and do not imply a ranking.
