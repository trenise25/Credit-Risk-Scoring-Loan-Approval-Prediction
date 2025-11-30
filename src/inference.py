import pandas as pd
import joblib
import os
import argparse

def load_model(model_dir):
    model = joblib.load(os.path.join(model_dir, 'xgboost_model.pkl'))
    scaler = joblib.load(os.path.join(model_dir, 'scaler.pkl'))
    return model, scaler

def predict(model, scaler, data):
    # Ensure data has correct columns (excluding ID if present)
    # Expected columns: Income, CreditScore, LoanAmount, LoanTerm, EmploymentYears
    
    # Scale features
    data_scaled = scaler.transform(data)
    
    # Predict
    prob = model.predict_proba(data_scaled)[:, 1]
    pred = model.predict(data_scaled)
    
    return pred, prob

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Credit Risk Inference')
    parser.add_argument('--income', type=float, help='Annual Income')
    parser.add_argument('--credit_score', type=int, help='Credit Score')
    parser.add_argument('--loan_amount', type=float, help='Loan Amount')
    parser.add_argument('--loan_term', type=int, help='Loan Term (months)')
    parser.add_argument('--employment_years', type=int, help='Years of Employment')
    
    args = parser.parse_args()
    
    if all(v is not None for v in [args.income, args.credit_score, args.loan_amount, args.loan_term, args.employment_years]):
        # Single prediction
        base_dir = os.path.dirname(os.path.dirname(__file__))
        model_dir = os.path.join(base_dir, 'models')
        
        if not os.path.exists(model_dir):
             print("Model directory not found. Please train the model first.")
             exit(1)

        model, scaler = load_model(model_dir)
        
        input_data = pd.DataFrame({
            'Income': [args.income],
            'CreditScore': [args.credit_score],
            'LoanAmount': [args.loan_amount],
            'LoanTerm': [args.loan_term],
            'EmploymentYears': [args.employment_years]
        })
        
        pred, prob = predict(model, scaler, input_data)
        
        status = "High Risk" if pred[0] == 1 else "Low Risk"
        print(f"\nPrediction: {status}")
        print(f"Risk Probability: {prob[0]:.4f}")
        
    else:
        print("Please provide all arguments for single prediction.")
        print("Example: python src/inference.py --income 50000 --credit_score 700 --loan_amount 15000 --loan_term 36 --employment_years 5")
