import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as ob
import os

# Import modular backend files
from src.data_loader import get_mall_customers_dataset, get_iris_dataset, get_wine_dataset
from src.preprocessing import check_missing_values, preprocess_features
from src.clustering_utils import (
    fit_isolation_forest,
    run_pca_projection,
    save_iforest_model
)

# Page Configuration
st.set_page_config(
    page_title="Isolation Forest Anomaly Studio",
    page_icon="🌲",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom premium CSS styling (compatible with both dark and light modes, no images, no paths)
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&display=swap');
    
    html, body, [class*="css"], .stMarkdown {
        font-family: 'Outfit', sans-serif;
    }
    
    .app-title {
        background: linear-gradient(135deg, #10b981 0%, #059669 50%, #047857 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
        font-size: 3rem !important;
        margin-bottom: 5px;
    }
    
    .app-subtitle {
        color: #64748b;
        font-size: 1.15rem;
        margin-top: 0px;
        margin-bottom: 25px;
        font-weight: 400;
    }
    
    .dashboard-card {
        background-color: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(100, 116, 139, 0.15);
        border-radius: 16px;
        padding: 20px;
        margin-bottom: 15px;
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
    }
    
    .dashboard-card:hover {
        border-color: rgba(16, 185, 129, 0.4);
        box-shadow: 0 10px 15px -3px rgba(16, 185, 129, 0.05);
        transform: translateY(-2px);
    }
    
    .status-badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 9999px;
        font-size: 0.85rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    
    .status-ready {
        background-color: rgba(16, 185, 129, 0.15);
        color: #10b981;
        border: 1px solid rgba(16, 185, 129, 0.3);
    }
    
    .status-warning {
        background-color: rgba(245, 158, 11, 0.15);
        color: #f59e0b;
        border: 1px solid rgba(245, 158, 11, 0.3);
    }
</style>
""", unsafe_allow_html=True)

# Session state initialization
if 'raw_data' not in st.session_state:
    st.session_state['raw_data'] = None
if 'df_preprocessed' not in st.session_state:
    st.session_state['df_preprocessed'] = None
if 'selected_features' not in st.session_state:
    st.session_state['selected_features'] = []
if 'anomaly_labels' not in st.session_state:
    st.session_state['anomaly_labels'] = None
if 'anomaly_scores' not in st.session_state:
    st.session_state['anomaly_scores'] = None
if 'iforest_model' not in st.session_state:
    st.session_state['iforest_model'] = None

# Sidebar Configuration (No workspace paths displayed)
with st.sidebar:
    st.markdown("### 🔌 Data Source")
    data_option = st.selectbox(
        "Choose Data Input Method:",
        ["Select Standard Dataset", "Upload Custom CSV/Excel"]
    )
    
    if data_option == "Select Standard Dataset":
        dataset_name = st.selectbox(
            "Select Dataset:",
            ["Mall Customers (with Outliers)", "Iris Flower Dataset", "Wine Chemical Profiles"]
        )
        if dataset_name == "Mall Customers (with Outliers)":
            st.session_state['raw_data'] = get_mall_customers_dataset()
        elif dataset_name == "Iris Flower Dataset":
            st.session_state['raw_data'] = get_iris_dataset()
        elif dataset_name == "Wine Chemical Profiles":
            st.session_state['raw_data'] = get_wine_dataset()
    else:
        uploaded_file = st.file_uploader("Upload CSV or Excel file", type=["csv", "xlsx", "xls"])
        if uploaded_file is not None:
            try:
                if uploaded_file.name.endswith('.csv'):
                    st.session_state['raw_data'] = pd.read_csv(uploaded_file)
                else:
                    st.session_state['raw_data'] = pd.read_excel(uploaded_file)
                st.success("File uploaded successfully!")
            except Exception as e:
                st.error(f"Error parsing file: {e}")

    st.markdown("---")
    st.markdown("### 📊 Pipeline Status")
    if st.session_state['raw_data'] is not None:
        st.markdown('Data Status: <span class="status-badge status-ready">Loaded</span>', unsafe_allow_html=True)
        if len(st.session_state['selected_features']) > 0:
            st.markdown('Features: <span class="status-badge status-ready">Selected</span>', unsafe_allow_html=True)
        else:
            st.markdown('Features: <span class="status-badge status-warning">Not Selected</span>', unsafe_allow_html=True)
            
        if st.session_state['anomaly_labels'] is not None:
            st.markdown('Model: <span class="status-badge status-ready">Fitted</span>', unsafe_allow_html=True)
        else:
            st.markdown('Model: <span class="status-badge status-warning">Not Fit</span>', unsafe_allow_html=True)
    else:
        st.markdown('Data Status: <span class="status-badge status-warning">Missing Data</span>', unsafe_allow_html=True)

# Title Header
st.markdown('<div class="app-title">Isolation Forest Anomaly Studio</div>', unsafe_allow_html=True)
st.markdown('<div class="app-subtitle">An interactive environment for unsupervised outlier isolation, decision boundary profiling, and dimensional anomaly visualization</div>', unsafe_allow_html=True)

if st.session_state['raw_data'] is None:
    st.warning("⚠️ Please select a dataset or upload a file in the sidebar to begin.")
else:
    df = st.session_state['raw_data'].copy()
    
    # Setup Tabs
    tab_data, tab_eda, tab_preprocess, tab_clustering, tab_profiling = st.tabs([
        "📁 Data Loader & Inspection",
        "📊 Exploratory Data Analysis",
        "⚙️ Preprocessing & Model Selection",
        "🎯 Anomaly Fitting & Projections",
        "📈 Outlier Profiling & Export"
    ])
    
    # -------------------------------------------------------------------------
    # TAB 1: DATA LOADER & INSPECTION
    # -------------------------------------------------------------------------
    with tab_data:
        st.markdown("### 📁 Data Summary")
        
        # Display KPI cards
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.markdown(f"""
            <div class="dashboard-card">
                <p style="margin:0; font-size:0.9rem; color:#64748b;">SAMPLES (ROWS)</p>
                <h2 style="margin:0; font-size:2rem; font-weight:700; color:#10b981;">{df.shape[0]}</h2>
            </div>
            """, unsafe_allow_html=True)
        with col2:
            st.markdown(f"""
            <div class="dashboard-card">
                <p style="margin:0; font-size:0.9rem; color:#64748b;">VARIABLES (COLUMNS)</p>
                <h2 style="margin:0; font-size:2rem; font-weight:700; color:#3b82f6;">{df.shape[1]}</h2>
            </div>
            """, unsafe_allow_html=True)
        with col3:
            num_cols = df.select_dtypes(include=[np.number]).shape[1]
            st.markdown(f"""
            <div class="dashboard-card">
                <p style="margin:0; font-size:0.9rem; color:#64748b;">NUMERICAL COLUMNS</p>
                <h2 style="margin:0; font-size:2rem; font-weight:700; color:#6366f1;">{num_cols}</h2>
            </div>
            """, unsafe_allow_html=True)
        with col4:
            missing_val = check_missing_values(df)
            status_color = "#10b981" if missing_val == 0 else "#ef4444"
            st.markdown(f"""
            <div class="dashboard-card">
                <p style="margin:0; font-size:0.9rem; color:#64748b;">MISSING ENTRIES</p>
                <h2 style="margin:0; font-size:2rem; font-weight:700; color:{status_color};">{missing_val}</h2>
            </div>
            """, unsafe_allow_html=True)
            
        st.markdown("#### Raw Data Preview")
        st.dataframe(df, use_container_width=True)
        
        st.markdown("#### Feature Explanatory Table")
        feature_info = []
        for col in df.columns:
            dtype = str(df[col].dtype)
            missing = df[col].isnull().sum()
            unique = df[col].nunique()
            sample_val = str(df[col].dropna().iloc[0]) if len(df[col].dropna()) > 0 else "N/A"
            feature_info.append({
                "Feature": col,
                "Type": dtype,
                "Missing": missing,
                "Unique Values": unique,
                "Sample Entry": sample_val
            })
        st.table(pd.DataFrame(feature_info))

    # -------------------------------------------------------------------------
    # TAB 2: EXPLORATORY DATA ANALYSIS
    # -------------------------------------------------------------------------
    with tab_eda:
        st.markdown("### 📊 Descriptive Exploratory Analysis")
        st.dataframe(df.describe().T, use_container_width=True)
        
        col_eda_1, col_eda_2 = st.columns([1, 1])
        
        numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        cleaned_num_cols = [c for c in numerical_cols if 'id' not in c.lower()]
        
        with col_eda_1:
            st.markdown("#### 📈 Numerical Distributions")
            if cleaned_num_cols:
                dist_col = st.selectbox("Choose feature to view distribution:", cleaned_num_cols, key="dist_sel")
                fig_hist = px.histogram(
                    df, x=dist_col, marginal="box", 
                    color_discrete_sequence=['#10b981'],
                    title=f"Distribution of {dist_col}",
                    template="plotly_dark"
                )
                fig_hist.update_layout(
                    font_family="Outfit",
                    plot_bgcolor='rgba(0,0,0,0)',
                    paper_bgcolor='rgba(0,0,0,0)'
                )
                st.plotly_chart(fig_hist, use_container_width=True)
            else:
                st.info("No numerical features available.")
                
        with col_eda_2:
            st.markdown("#### 🔗 Variable Correlation Matrix")
            if len(cleaned_num_cols) > 1:
                corr_matrix = df[cleaned_num_cols].corr()
                fig_corr = px.imshow(
                    corr_matrix, 
                    labels=dict(color="Correlation"),
                    x=cleaned_num_cols,
                    y=cleaned_num_cols,
                    color_continuous_scale="Viridis",
                    title="Pearson Correlation Heatmap",
                    template="plotly_dark",
                    aspect="auto"
                )
                fig_corr.update_layout(
                    font_family="Outfit",
                    plot_bgcolor='rgba(0,0,0,0)',
                    paper_bgcolor='rgba(0,0,0,0)'
                )
                st.plotly_chart(fig_corr, use_container_width=True)
            else:
                st.info("At least 2 numerical features are required for a correlation heatmap.")
                
        st.markdown("#### 🔀 Pairwise Interactive Scatter Plot")
        if len(cleaned_num_cols) >= 2:
            col_sc1, col_sc2, col_sc3 = st.columns(3)
            with col_sc1:
                sc_x = st.selectbox("X-Axis Field:", cleaned_num_cols, index=0)
            with col_sc2:
                idx_y = 1 if len(cleaned_num_cols) > 1 else 0
                sc_y = st.selectbox("Y-Axis Field:", cleaned_num_cols, index=idx_y)
            with col_sc3:
                categorical_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()
                sc_color = st.selectbox("Color mapping variable (Optional):", ["None"] + categorical_cols)
                
            fig_scatter = px.scatter(
                df, x=sc_x, y=sc_y, 
                color=None if sc_color == "None" else sc_color,
                color_discrete_sequence=px.colors.qualitative.Plotly,
                title=f"{sc_x} vs {sc_y}",
                template="plotly_dark"
            )
            fig_scatter.update_layout(
                font_family="Outfit",
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)'
            )
            st.plotly_chart(fig_scatter, use_container_width=True)

    # -------------------------------------------------------------------------
    # TAB 3: PREPROCESSING & MODEL SELECTION
    # -------------------------------------------------------------------------
    with tab_preprocess:
        st.markdown("### ⚙️ Preprocessing & Isolation Forest Hyperparameters")
        
        col_p1, col_p2 = st.columns([1, 1])
        with col_p1:
            st.markdown("#### Preprocessing Settings")
            all_cols = df.columns.tolist()
            default_selected = [c for c in cleaned_num_cols if 'id' not in c.lower()]
            
            selected_features = st.multiselect(
                "Select features to include in anomaly detection:",
                all_cols,
                default=default_selected,
                key="feats_multiselect"
            )
            st.session_state['selected_features'] = selected_features
            
            scaling_method = st.radio(
                "Select feature scaling method:",
                ["StandardScaler (Mean=0, Std=1)", "MinMaxScaler (Range 0 to 1)", "No Scaling"],
                key="scaling_radio"
            )
            
        with col_p2:
            st.markdown("#### Preprocessed Data Preview")
            if len(selected_features) > 0:
                df_scaled, cat_encoded = preprocess_features(df, selected_features, scaling_method)
                st.session_state['df_preprocessed'] = df_scaled
                
                if df_scaled is not None:
                    st.dataframe(df_scaled.head(5), use_container_width=True)
            else:
                st.session_state['df_preprocessed'] = None
                st.error("Please select features to enable preprocessing.")
                df_scaled = None
                
        st.markdown("---")
        st.markdown("#### 🌲 Isolation Forest Hyperparameter Meanings")
        
        col_h1, col_h2, col_h3 = st.columns(3)
        with col_h1:
            st.markdown("""
            ##### 🌳 Estimators Count
            The number of isolation trees to build in the ensemble forest (typically 100). More trees lead to more stable anomaly scores, but increase computing overhead.
            """)
        with col_h2:
            st.markdown("""
            ##### 🧪 Contamination Rate
            The expected proportion of outliers/anomalies in the dataset (e.g. 0.05 for 5% anomalies). If set to 'auto', Scikit-learn automatically optimizes the threshold score based on the model's assumptions.
            """)
        with col_h3:
            st.markdown("""
            ##### 🌿 Max Samples & Bootstrap
            `Max Samples` controls how many records are drawn to build each individual tree. `Bootstrap` controls whether samples are drawn with replacement. Using random subsets enhances model robustness against noise.
            """)

    # -------------------------------------------------------------------------
    # TAB 4: ANOMALY FITTING & PROJECTIONS
    # -------------------------------------------------------------------------
    with tab_clustering:
        st.markdown("### 🎯 Anomaly Fitting")
        
        df_scaled = st.session_state['df_preprocessed']
        if df_scaled is None:
            st.error("Please configure features and scaling on the Preprocessing tab.")
        else:
            col_m1, col_m2 = st.columns([1, 3])
            
            with col_m1:
                st.markdown("#### Model Configurations")
                n_estimators = st.slider("Trees Count (n_estimators):", min_value=50, max_value=500, value=100, step=25)
                
                contam_option = st.radio("Contamination Selection:", ["Automatic ('auto')", "Custom Contamination Rate"])
                if contam_option.startswith("Automatic"):
                    contamination = 'auto'
                else:
                    contamination = st.slider("Expected Outlier Ratio:", min_value=0.01, max_value=0.50, value=0.05, step=0.01)
                    
                bootstrap = st.checkbox("Enable Bootstrapping", value=False)
                max_features = st.slider("Max Features Subspace Ratio:", min_value=0.1, max_value=1.0, value=1.0, step=0.1)
                random_state = st.number_input("Random Seed:", min_value=0, max_value=9999, value=42)
                
                fit_clicked = st.button("🚀 Fit Isolation Forest", type="primary", use_container_width=True)
                
                # Auto-run fitting
                run_fitting = fit_clicked or 'anomaly_labels' not in st.session_state or st.session_state.get('last_est') != n_estimators or st.session_state.get('last_cont') != str(contamination)
                
                if run_fitting:
                    st.session_state['last_est'] = n_estimators
                    st.session_state['last_cont'] = str(contamination)
                    
                    with st.spinner("Fitting Isolation Forest model..."):
                        try:
                            model, labels, scores = fit_isolation_forest(
                                df_scaled,
                                n_estimators=n_estimators,
                                contamination=contamination,
                                bootstrap=bootstrap,
                                max_features=max_features,
                                random_state=random_state
                            )
                            st.session_state['iforest_model'] = model
                            st.session_state['anomaly_labels'] = labels
                            st.session_state['anomaly_scores'] = scores
                        except Exception as e:
                            st.error(f"Error fitting Isolation Forest: {e}")
            
            with col_m2:
                if st.session_state['anomaly_labels'] is not None:
                    labels = st.session_state['anomaly_labels']
                    scores = st.session_state['anomaly_scores']
                    
                    total_pts = len(labels)
                    # Outliers are labeled -1, Inliers labeled 1
                    n_outliers = np.sum(labels == -1)
                    n_inliers = np.sum(labels == 1)
                    pct_outliers = (n_outliers / total_pts) * 100
                    
                    # Display metrics in premium KPI cards
                    cm1, cm2, cm3, cm4 = st.columns(4)
                    with cm1:
                        st.markdown(f"""
                        <div class="dashboard-card">
                            <p style="margin:0; font-size:0.85rem; color:#64748b;">CONTAMINATION MODE</p>
                            <h2 style="margin:0; font-size:1.8rem; font-weight:700; color:#10b981;">{str(contamination)}</h2>
                        </div>
                        """, unsafe_allow_html=True)
                    with cm2:
                        st.markdown(f"""
                        <div class="dashboard-card">
                            <p style="margin:0; font-size:0.85rem; color:#64748b;">ANOMALIES DETECTED</p>
                            <h2 style="margin:0; font-size:1.8rem; font-weight:700; color:#ef4444;">{n_outliers}</h2>
                        </div>
                        """, unsafe_allow_html=True)
                    with cm3:
                        st.markdown(f"""
                        <div class="dashboard-card">
                            <p style="margin:0; font-size:0.85rem; color:#64748b;">NORMAL RECORDS</p>
                            <h2 style="margin:0; font-size:1.8rem; font-weight:700; color:#10b981;">{n_inliers}</h2>
                        </div>
                        """, unsafe_allow_html=True)
                    with cm4:
                        st.markdown(f"""
                        <div class="dashboard-card">
                            <p style="margin:0; font-size:0.85rem; color:#64748b;">OUTLIERS RATIO</p>
                            <h2 style="margin:0; font-size:1.8rem; font-weight:700; color:#ef4444;">{pct_outliers:.2f}%</h2>
                        </div>
                        """, unsafe_allow_html=True)
                        
                    # Continuous score distribution
                    st.markdown("#### 📊 Anomaly Score Distribution (Decision Function)")
                    st.write("Decision scores below `0.0` (red cutoff boundary line) represent isolated anomalies. The lower the score, the more anomalous the record.")
                    
                    fig_dist = ob.Figure()
                    fig_dist.add_trace(ob.Histogram(
                        x=scores,
                        nbinsx=40,
                        marker_color='#10b981',
                        opacity=0.75,
                        name="Sample Density"
                    ))
                    
                    # Highlight anomaly cutoff line
                    # In scikit-learn, decision_function value <= 0 represents anomalies
                    fig_dist.add_vline(x=0.0, line_width=3, line_dash="dash", line_color="#ef4444", annotation_text="Anomaly Boundary Cutoff")
                    
                    fig_dist.update_layout(
                        title="Distribution of Anomaly Decision Scores",
                        xaxis_title="Decision Score (Lower values indicate higher outlierness)",
                        yaxis_title="Count",
                        template="plotly_dark",
                        height=350,
                        margin=dict(l=20, r=20, t=40, b=20)
                    )
                    st.plotly_chart(fig_dist, use_container_width=True)
                    
                    # Visualizing anomalies in PCA Space
                    st.markdown("#### 🌌 Dimensionality Projections (PCA)")
                    st.write("Anomalies are highlighted in red (Outliers) while normal instances are colored in teal (Inliers). Point sizes are scaled based on their anomaly index (absolute negative score) so extreme outliers stand out larger.")
                    
                    num_features = df_scaled.shape[1]
                    
                    if num_features >= 2:
                        pca_res, variance_ratio = run_pca_projection(df_scaled, n_components=3)
                        
                        df_viz = df.copy()
                        df_viz['PCA1'] = pca_res[:, 0]
                        df_viz['PCA2'] = pca_res[:, 1]
                        if pca_res.shape[1] == 3:
                            df_viz['PCA3'] = pca_res[:, 2]
                            
                        # Map Status
                        df_viz['OutlierStatus'] = ['Outlier' if l == -1 else 'Inlier' for l in labels]
                        df_viz['AnomalyScore'] = scores
                        # Sizing anomalies: normal = small (4), outliers sized by their negative score magnitude
                        point_sizes = []
                        for s in scores:
                            if s < 0:
                                point_sizes.append(abs(s) * 45 + 10)
                            else:
                                point_sizes.append(6.0)
                        df_viz['PointSize'] = point_sizes
                        
                        # Color mapping
                        color_palette = {'Inlier': '#10b981', 'Outlier': '#ef4444'}
                        
                        viz_tab2d, viz_tab3d = st.tabs(["2D PCA Projection", "3D PCA Projection"])
                        
                        with viz_tab2d:
                            if num_features == 2:
                                x_col, y_col = df_scaled.columns[0], df_scaled.columns[1]
                                fig_2d = px.scatter(
                                    df_viz, x=x_col, y=y_col,
                                    color='OutlierStatus',
                                    size='PointSize',
                                    color_discrete_map=color_palette,
                                    hover_data=dict(AnomalyScore=True, OutlierStatus=True, PointSize=False),
                                    title=f"2D Representation: {x_col} vs {y_col}",
                                    template="plotly_dark"
                                )
                            else:
                                fig_2d = px.scatter(
                                    df_viz, x='PCA1', y='PCA2',
                                    color='OutlierStatus',
                                    size='PointSize',
                                    color_discrete_map=color_palette,
                                    hover_data=dict(AnomalyScore=True, OutlierStatus=True, PCA1=False, PCA2=False, PointSize=False),
                                    title=f"PCA 2D Cluster Space (Explained Variance: {variance_ratio[0]*100:.1f}% + {variance_ratio[1]*100:.1f}%)",
                                    template="plotly_dark"
                                )
                            fig_2d.update_layout(
                                font_family="Outfit",
                                plot_bgcolor='rgba(0,0,0,0)',
                                paper_bgcolor='rgba(0,0,0,0)'
                            )
                            st.plotly_chart(fig_2d, use_container_width=True)
                            
                        with viz_tab3d:
                            if pca_res.shape[1] == 3:
                                fig_3d = px.scatter_3d(
                                    df_viz, x='PCA1', y='PCA2', z='PCA3',
                                    color='OutlierStatus',
                                    size='PointSize',
                                    color_discrete_map=color_palette,
                                    hover_data=dict(AnomalyScore=True, OutlierStatus=True, PCA1=False, PCA2=False, PCA3=False, PointSize=False),
                                    title=f"PCA 3D Space (Explained Variance: {variance_ratio[0]*100:.1f}% + {variance_ratio[1]*100:.1f}% + {variance_ratio[2]*100:.1f}%)",
                                    template="plotly_dark",
                                    height=600
                                )
                                fig_3d.update_layout(
                                    font_family="Outfit",
                                    paper_bgcolor='rgba(0,0,0,0)'
                                )
                                st.plotly_chart(fig_3d, use_container_width=True)
                            else:
                                st.info("Requires at least 3 features in scaled space to construct a 3D PCA plot.")
                    else:
                        st.info("Dimensionality projections require at least 2 select features.")

    # -------------------------------------------------------------------------
    # TAB 5: OUTLIER PROFILING & EXPORT
    # -------------------------------------------------------------------------
    with tab_profiling:
        st.markdown("### 📈 Outlier Profiling and Interpretability")
        
        if st.session_state['anomaly_labels'] is None:
            st.error("Please run and fit your model on the Model Training tab first.")
        else:
            labels = st.session_state['anomaly_labels']
            scores = st.session_state['anomaly_scores']
            
            df_profile = df.copy()
            df_profile['AnomalyLabel'] = ['Outlier' if l == -1 else 'Inlier' for l in labels]
            df_profile['DecisionScore'] = scores
            
            # 1. Box plots comparison
            st.markdown("#### 🔍 Compare Feature Distributions (Inlier vs Outlier)")
            st.write("Compare box plots for different features between normal records and anomalies to identify what properties make the outliers stand out.")
            
            numeric_cols_profile = df.select_dtypes(include=[np.number]).columns.tolist()
            numeric_cols_profile = [c for c in numeric_cols_profile if 'id' not in c.lower()]
            
            if numeric_cols_profile:
                box_feat = st.selectbox("Select feature to compare:", numeric_cols_profile)
                
                fig_box = px.box(
                    df_profile, x='AnomalyLabel', y=box_feat,
                    color='AnomalyLabel',
                    color_discrete_map={'Inlier': '#10b981', 'Outlier': '#ef4444'},
                    points="all",
                    title=f"Distribution of {box_feat} for Inliers vs Outliers",
                    template="plotly_dark"
                )
                fig_box.update_layout(
                    font_family="Outfit",
                    plot_bgcolor='rgba(0,0,0,0)',
                    paper_bgcolor='rgba(0,0,0,0)'
                )
                st.plotly_chart(fig_box, use_container_width=True)
            
            # 2. Mean comparison table
            st.markdown("#### 🔬 Grouped Feature Averages")
            mean_comparison = df_profile.groupby('AnomalyLabel')[numeric_cols_profile].mean().reset_index()
            st.dataframe(mean_comparison, use_container_width=True)
            
            st.markdown("---")
            st.markdown("#### 💾 Export Data & Trained Model State")
            st.dataframe(df_profile.head(10), use_container_width=True)
            
            col_exp_1, col_exp_2 = st.columns(2)
            
            with col_exp_1:
                st.markdown("##### 1. Export Dataset CSV")
                csv_data = df_profile.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="📥 Download Labeled Dataset CSV",
                    data=csv_data,
                    file_name="isolation_forest_anomalies.csv",
                    mime="text/csv",
                    type="primary",
                    use_container_width=True
                )
                
            with col_exp_2:
                st.markdown("##### 2. Export Model Binary")
                model_obj = st.session_state.get('iforest_model')
                if model_obj is not None:
                    filename = "iforest_model.pkl"
                    features_list = st.session_state['selected_features']
                    scale_opt = scaling_method
                    
                    try:
                        filepath = save_iforest_model(model_obj, features_list, scale_opt, filename)
                        
                        with open(filepath, 'rb') as f:
                            model_bytes = f.read()
                            
                        st.download_button(
                            label="📥 Save and Download Model Binary (.pkl)",
                            data=model_bytes,
                            file_name=filename,
                            mime="application/octet-stream",
                            type="secondary",
                            use_container_width=True
                        )
                    except Exception as e:
                        st.error(f"Error compiling model pickle: {e}")
                else:
                    st.info("No model object found to serialize.")
