import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler

def check_missing_values(df):
    """Calculates missing values in the dataframe."""
    return df.isnull().sum().sum()

def preprocess_features(df, selected_features, scaling_method):
    """
    Subselects selected features from the dataframe, encodes categorical features
    using one-hot encoding, and scales the numerical features.
    
    Returns:
        df_scaled: The preprocessed and scaled DataFrame.
        categorical_encoded: List of categorical columns that were one-hot encoded.
    """
    if not selected_features:
        return None, []
    
    # Subselect features and drop NaNs in the selected columns
    df_subset = df[selected_features].dropna()
    
    # Identify categorical columns
    categorical_cols = df_subset.select_dtypes(exclude=[np.number]).columns.tolist()
    
    # Perform One-Hot Encoding
    if categorical_cols:
        df_encoded = pd.get_dummies(df_subset, columns=categorical_cols, drop_first=True)
    else:
        df_encoded = df_subset.copy()
        
    # Apply Scaling
    if scaling_method == "StandardScaler":
        scaler = StandardScaler()
        scaled_values = scaler.fit_transform(df_encoded)
        df_scaled = pd.DataFrame(scaled_values, columns=df_encoded.columns, index=df_encoded.index)
    elif scaling_method == "MinMaxScaler":
        scaler = MinMaxScaler()
        scaled_values = scaler.fit_transform(df_encoded)
        df_scaled = pd.DataFrame(scaled_values, columns=df_encoded.columns, index=df_encoded.index)
    else:
        df_scaled = df_encoded.copy()
        
    return df_scaled, categorical_cols
