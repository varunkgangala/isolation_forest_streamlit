import pandas as pd
import numpy as np
import os
from sklearn.datasets import load_iris, load_wine

def get_data_dir():
    """Gets the path to the data directory and ensures it exists."""
    current_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(os.path.dirname(current_dir), 'data')
    os.makedirs(data_dir, exist_ok=True)
    return data_dir

def get_mall_customers_dataset():
    """Generates a synthetic yet highly realistic Mall Customers dataset with injected outliers and caches it in data/."""
    data_dir = get_data_dir()
    file_path = os.path.join(data_dir, 'mall_customers.csv')
    
    if os.path.exists(file_path):
        return pd.read_csv(file_path)
    
    np.random.seed(42)
    n_samples = 200
    
    customer_ids = np.arange(1, n_samples + 1)
    genders = np.random.choice(['Male', 'Female'], size=n_samples)
    ages = np.random.randint(18, 70, size=n_samples)
    
    income = np.zeros(n_samples)
    spending = np.zeros(n_samples)
    sizes = [40, 40, 40, 40, 40]
    
    idx = 0
    for i, size in enumerate(sizes):
        start, end = idx, idx + size
        if i == 0:  # Low Income, Low Spending
            income[start:end] = np.random.normal(25, 4, size)
            spending[start:end] = np.random.normal(21, 6, size)
        elif i == 1:  # Low Income, High Spending
            income[start:end] = np.random.normal(26, 4, size)
            spending[start:end] = np.random.normal(78, 6, size)
        elif i == 2:  # High Income, Low Spending
            income[start:end] = np.random.normal(86, 7, size)
            spending[start:end] = np.random.normal(17, 6, size)
        elif i == 3:  # High Income, High Spending
            income[start:end] = np.random.normal(86, 7, size)
            spending[start:end] = np.random.normal(82, 6, size)
        elif i == 4:  # Medium Income, Medium Spending
            income[start:end] = np.random.normal(55, 5, size)
            spending[start:end] = np.random.normal(49, 5, size)
        idx += size
        
    spending = np.clip(spending, 1, 100).astype(int)
    income = np.clip(income, 15, 140).astype(int)
    
    df = pd.DataFrame({
        'CustomerID': customer_ids,
        'Gender': genders,
        'Age': ages,
        'Annual Income (k$)': income,
        'Spending Score (1-100)': spending
    })
    
    # Inject 8 distinct anomalies/outliers
    # 1. Extremely old buyer with high spending score
    df.loc[12, ['Age', 'Annual Income (k$)', 'Spending Score (1-100)']] = [82, 45, 95]
    # 2. Extremely young buyer with very high income but zero spending score
    df.loc[38, ['Age', 'Annual Income (k$)', 'Spending Score (1-100)']] = [19, 138, 2]
    # 3. High income, low age, high spending (super extreme shopper)
    df.loc[72, ['Age', 'Annual Income (k$)', 'Spending Score (1-100)']] = [22, 140, 99]
    # 4. Low income, high age, high spending
    df.loc[99, ['Age', 'Annual Income (k$)', 'Spending Score (1-100)']] = [75, 18, 90]
    # 5. Middle income, very high age, low spending
    df.loc[125, ['Age', 'Annual Income (k$)', 'Spending Score (1-100)']] = [85, 60, 5]
    # 6. Out-of-bounds income and spending
    df.loc[154, ['Age', 'Annual Income (k$)', 'Spending Score (1-100)']] = [45, 160, 98]
    # 7. Extreme poor income, extremely high spending
    df.loc[171, ['Age', 'Annual Income (k$)', 'Spending Score (1-100)']] = [30, 8, 98]
    # 8. Extreme rich income, extremely low spending
    df.loc[189, ['Age', 'Annual Income (k$)', 'Spending Score (1-100)']] = [50, 165, 3]
    
    # Cache to CSV
    df.to_csv(file_path, index=False)
    return df

def get_iris_dataset():
    """Loads the Iris dataset, maps target names, and caches it in data/."""
    data_dir = get_data_dir()
    file_path = os.path.join(data_dir, 'iris.csv')
    
    if os.path.exists(file_path):
        return pd.read_csv(file_path)
    
    data = load_iris(as_frame=True)
    df = data.frame
    df = df.rename(columns={'target': 'Species'})
    species_map = {0: 'setosa', 1: 'versicolor', 2: 'virginica'}
    df['Species'] = df['Species'].map(species_map)
    
    df.to_csv(file_path, index=False)
    return df

def get_wine_dataset():
    """Loads the Wine dataset, maps target names, and caches it in data/."""
    data_dir = get_data_dir()
    file_path = os.path.join(data_dir, 'wine.csv')
    
    if os.path.exists(file_path):
        return pd.read_csv(file_path)
    
    data = load_wine(as_frame=True)
    df = data.frame
    df = df.rename(columns={'target': 'Class'})
    class_map = {0: 'class_0', 1: 'class_1', 2: 'class_2'}
    df['Class'] = df['Class'].map(class_map)
    
    df.to_csv(file_path, index=False)
    return df
