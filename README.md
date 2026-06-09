# Isolation Forest Anomaly Studio 🌲

A modular, professional-grade Streamlit application implementing a complete end-to-end **Isolation Forest** anomaly detection data science workflow.

## Project Structure

This project maintains a clean, production-ready directory structure separating concerns between raw data, serialized models, backend utility functions, and the frontend user interface:

```
isolation-forest-dashboard/
├── data/                       # Contains cached dataset CSV files
│   ├── mall_customers.csv
│   ├── iris.csv
│   └── wine.csv
├── models/                     # Contains serialized trained model binaries (.pkl)
│   └── iforest_model.pkl
├── src/                        # Core algorithmic and processing scripts
│   ├── __init__.py             # Src package initializer
│   ├── data_loader.py          # Data ingestion and synthetic dataset generation
│   ├── preprocessing.py        # Feature cleaning, encoding, and scaling
│   └── clustering_utils.py     # Isolation Forest modeling and PCA projections
├── app.py                      # Streamlit dashboard frontend user interface
├── README.md                   # Documentation and run instructions
└── requirements.txt            # Package dependencies
```

---

## Technical Features

1. **📁 Data Ingestion & Overview**:
   - Upload custom `.csv` or `.xlsx`/`.xls` files or load built-in datasets.
   - Built-in datasets: Mall Customers (with injected outliers), Iris Flowers, and Wine Chemical Profiles.
   - Summarizes features, data types, missing records, and unique entries automatically.

2. **📊 Exploratory Data Analysis (EDA)**:
   - Descriptive statistical summaries.
   - Multi-axis scatter plots with optional categorical color-encoding.
   - Interactive Plotly distribution histograms and Pearson correlation heatmaps.

3. **⚙️ Preprocessing & Model Selection**:
   - Subselect target columns and apply normalizers (`StandardScaler` or `MinMaxScaler`).
   - One-hot encode categorical features.
   - Educational resource explaining parameter cards: Trees Count (`n_estimators`), Contamination rate, and Bootstrapping features.

4. **🎯 Anomaly Fitting & Projections**:
   - Fit the Isolation Forest model using estimator counts, contamination constraints (automatic vs custom ratios), subset sample features, bootstrapping, and seed parameters.
   - Displays anomaly detection metrics: Inlier counts, outlier counts, and percentage ratio.
   - Plots the continuous **Anomaly Score Distribution** (decision scores) with a red cutoff boundary line separating normal records from outliers.
   - Project high-dimensional feature spaces onto interactive 2D and 3D PCA scatter plots, coloring normal records green (Inliers) and outliers red (Outliers). Point sizes are scaled based on outlier index magnitude to draw attention to extreme cases.

5. **📈 Outlier Profiling & Export**:
   - Interactive comparative Box Plots allowing users to select features and compare inliers vs outliers side-by-side to understand *why* outliers were isolated.
   - Grouped feature means table showing average characteristics of inliers vs outliers.
   - Export results: Download CSV files containing labels and decision scores, and download the serialized model binary (`.pkl`).

---

## Getting Started

### 1. Position Workspace

Ensure you position your current working directory to the project root:
```bash
cd isolation-forest-dashboard
```

### 2. Install Packages

Run `pip` to install dependencies listed in `requirements.txt`:
```bash
pip install -r requirements.txt
```

### 3. Launch App

Execute the Streamlit server locally:
```bash
streamlit run app.py
```

The application will run on a local port and open a web browser pointing to `http://localhost:8501`.
