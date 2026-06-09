import numpy as np
import pandas as pd
import pickle
import os
from sklearn.ensemble import IsolationForest
from sklearn.decomposition import PCA

def fit_isolation_forest(df_scaled, n_estimators=100, max_samples='auto', contamination='auto', max_features=1.0, bootstrap=False, random_state=42):
    """
    Fits Scikit-Learn's IsolationForest model for anomaly detection.
    
    Returns:
        model: Fitted IsolationForest object.
        labels: Inlier (1) vs Outlier (-1) labels.
        scores: Continuous anomaly score (decision_function value). Lower means more anomalous.
    """
    # Build model
    model = IsolationForest(
        n_estimators=n_estimators,
        max_samples=max_samples,
        contamination=contamination,
        max_features=max_features,
        bootstrap=bootstrap,
        random_state=random_state,
        n_jobs=-1
    )
    
    model.fit(df_scaled)
    labels = model.predict(df_scaled)
    # decision_function: positive score means inlier, negative score means outlier/anomaly
    scores = model.decision_function(df_scaled)
    
    return model, labels, scores

def run_pca_projection(df_scaled, n_components=3):
    """
    Projects high-dimensional data into 2D or 3D space using PCA.
    """
    num_features = df_scaled.shape[1]
    n_comp = min(n_components, num_features)
    
    pca = PCA(n_components=n_comp)
    pca_result = pca.fit_transform(df_scaled)
    explained_variance = pca.explained_variance_ratio_
    
    return pca_result, explained_variance

def save_iforest_model(model, features_used, scaling_method, filename):
    """
    Saves the trained IsolationForest model configuration in the models/ directory.
    """
    current_dir = os.path.dirname(os.path.abspath(__file__))
    models_dir = os.path.join(os.path.dirname(current_dir), 'models')
    os.makedirs(models_dir, exist_ok=True)
    
    file_path = os.path.join(models_dir, filename)
    
    payload = {
        'model': model,
        'features_used': features_used,
        'scaling_method': scaling_method
    }
    
    with open(file_path, 'wb') as f:
        pickle.dump(payload, f)
        
    return file_path
