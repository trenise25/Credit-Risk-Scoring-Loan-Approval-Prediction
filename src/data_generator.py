import pandas as pd
import numpy as np
import os

def generate_data(n_samples=10000, random_state=42):
    np.random.seed(random_state)
    
    # Generate features
    ids = np.arange(1000, 1000 + n_samples)
    income = np.random.normal(50000, 15000, n_samples).astype(int)
    credit_score = np.random.randint(300, 850, n_samples)
    loan_amount = np.random.normal(15000, 5000, n_samples).astype(int)
    loan_term = np.random.choice([12, 24, 36, 48, 60], n_samples)
    employment_years = np.random.randint(0, 30, n_samples)
    
    # Generate target (Risk) based on some logic + noise
    # Higher credit score & income -> Lower risk (0)
    # Lower credit score & income -> Higher risk (1)
    
    risk_prob = (
        (850 - credit_score) / 550 * 0.5 + 
        (100000 - income) / 100000 * 0.3 +
        (loan_amount) / 50000 * 0.2
    )
    risk_prob = np.clip(risk_prob, 0, 1)
    
    # Add some noise
    risk_prob += np.random.normal(0, 0.1, n_samples)
    risk_prob = np.clip(risk_prob, 0, 1)
    
    loan_status = (risk_prob > 0.5).astype(int) # 1 = High Risk (Default), 0 = Low Risk (Approved)
    
    df = pd.DataFrame({
        'ApplicantID': ids,
        'Income': income,
        'CreditScore': credit_score,
        'LoanAmount': loan_amount,
        'LoanTerm': loan_term,
        'EmploymentYears': employment_years,
        'RiskScore': risk_prob,
        'LoanStatus': loan_status
    })
    
    # Ensure no negative values for financial metrics
    df['Income'] = df['Income'].apply(lambda x: max(0, x))
    df['LoanAmount'] = df['LoanAmount'].apply(lambda x: max(0, x))
    
    return df

if __name__ == "__main__":
    print("Generating synthetic dataset...")
    df = generate_data()
    
    output_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'credit_risk_dataset.csv')
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    df.to_csv(output_path, index=False)
    print(f"Dataset saved to {output_path}")
    print(df.head())
    print(f"\nClass distribution:\n{df['LoanStatus'].value_counts(normalize=True)}")
