import pandas as pd
import joblib
import os
from preprocessing import load_data, preprocess_data

def export_results(data_path, model_path, scaler_path, output_path):
    # Load resources
    df = load_data(data_path)
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    
    # Preprocess (we need to apply same scaling, but keep original DF for context)
    # Note: In a real scenario, we'd have a more robust pipeline to handle this.
    # Here we'll just re-do the scaling on the full dataset for the sake of the dashboard export
    
    X = df.drop(columns=['LoanStatus', 'ApplicantID'])
    X_scaled = scaler.transform(X)
    X_scaled_df = pd.DataFrame(X_scaled, columns=X.columns)
    
    # Predict
    probs = model.predict_proba(X_scaled_df)[:, 1]
    preds = model.predict(X_scaled_df)
    
    # Add predictions to original dataframe
    df['Predicted_Risk_Prob'] = probs
    df['Predicted_Loan_Status'] = preds # 1 = High Risk, 0 = Low Risk
    
    # Feature Importance
    importance = model.feature_importances_
    feature_names = X.columns
    feat_imp_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': importance
    }).sort_values(by='Importance', ascending=False)
    
    # Save
    df.to_csv(output_path, index=False)
    feat_imp_df.to_csv(output_path.replace('.csv', '_feature_importance.csv'), index=False)
    
    print(f"Exported predictions to {output_path}")
    print(f"Exported feature importance to {output_path.replace('.csv', '_feature_importance.csv')}")

if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.dirname(__file__))
    data_path = os.path.join(base_dir, 'data', 'credit_risk_dataset.csv')
    model_path = os.path.join(base_dir, 'models', 'xgboost_model.pkl')
    scaler_path = os.path.join(base_dir, 'models', 'scaler.pkl')
    output_path = os.path.join(base_dir, 'data', 'dashboard_data.csv')
    
    if os.path.exists(model_path):
        export_results(data_path, model_path, scaler_path, output_path)
    else:
        print("Model not found. Please run train.py first.")
