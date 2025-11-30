import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
import os

def load_data(filepath):
    return pd.read_csv(filepath)

def preprocess_data(df, target_col='LoanStatus', test_size=0.2, random_state=42):
    # Separate features and target
    # Drop ID and RiskScore (RiskScore is the ground truth probability, so it's a cheat feature)
    X = df.drop(columns=[target_col, 'ApplicantID', 'RiskScore']) 
    y = df[target_col]
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)
    
    # Scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Convert back to dataframe for convenience (optional, but good for debugging)
    X_train_scaled = pd.DataFrame(X_train_scaled, columns=X.columns)
    X_test_scaled = pd.DataFrame(X_test_scaled, columns=X.columns)
    
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler

def apply_smote(X_train, y_train, random_state=42):
    smote = SMOTE(random_state=random_state)
    X_resampled, y_resampled = smote.fit_resample(X_train, y_train)
    return X_resampled, y_resampled

if __name__ == "__main__":
    data_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'credit_risk_dataset.csv')
    if not os.path.exists(data_path):
        print(f"Error: Data file not found at {data_path}")
        exit(1)
        
    print("Loading data...")
    df = load_data(data_path)
    
    print("Preprocessing data...")
    X_train, X_test, y_train, y_test, scaler = preprocess_data(df)
    
    print(f"Original training shape: {X_train.shape}")
    print(f"Class distribution before SMOTE:\n{y_train.value_counts(normalize=True)}")
    
    print("Applying SMOTE...")
    X_train_res, y_train_res = apply_smote(X_train, y_train)
    
    print(f"Resampled training shape: {X_train_res.shape}")
    print(f"Class distribution after SMOTE:\n{y_train_res.value_counts(normalize=True)}")
    
    # Save processed data for training
    # In a real pipeline, we might save these as artifacts
    # For now, we will just print success
    print("Preprocessing complete.")
