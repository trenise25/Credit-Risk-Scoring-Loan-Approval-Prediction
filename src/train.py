import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score, roc_curve
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os
from preprocessing import load_data, preprocess_data, apply_smote

def train_model(X_train, y_train):
    # Initialize XGBoost Classifier
    model = xgb.XGBClassifier(
        objective='binary:logistic',
        n_estimators=100,
        learning_rate=0.1,
        max_depth=5,
        random_state=42,
        use_label_encoder=False,
        eval_metric='logloss'
    )
    
    model.fit(X_train, y_train)
    return model

def evaluate_model(model, X_test, y_test, output_dir):
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    
    # Metrics
    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)
    
    print(f"Accuracy: {acc:.4f}")
    print(f"ROC-AUC: {auc:.4f}")
    print("\nClassification Report:\n", classification_report(y_test, y_pred))
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title('Confusion Matrix')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.savefig(os.path.join(output_dir, 'confusion_matrix.png'))
    plt.close()
    
    # ROC Curve
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, label=f'AUC = {auc:.2f}')
    plt.plot([0, 1], [0, 1], 'k--')
    plt.title('ROC Curve')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.legend()
    plt.savefig(os.path.join(output_dir, 'roc_curve.png'))
    plt.close()
    
    return acc, auc

if __name__ == "__main__":
    # Paths
    base_dir = os.path.dirname(os.path.dirname(__file__))
    data_path = os.path.join(base_dir, 'data', 'credit_risk_dataset.csv')
    output_dir = os.path.join(base_dir, 'models')
    os.makedirs(output_dir, exist_ok=True)
    
    # Load and Preprocess
    print("Loading and preprocessing data...")
    df = load_data(data_path)
    X_train, X_test, y_train, y_test, scaler = preprocess_data(df)
    
    # SMOTE
    print("Applying SMOTE...")
    X_train_res, y_train_res = apply_smote(X_train, y_train)
    
    # Train
    print("Training XGBoost model...")
    model = train_model(X_train_res, y_train_res)
    
    # Evaluate
    print("Evaluating model...")
    evaluate_model(model, X_test, y_test, output_dir)
    
    # Save Model
    joblib.dump(model, os.path.join(output_dir, 'xgboost_model.pkl'))
    joblib.dump(scaler, os.path.join(output_dir, 'scaler.pkl'))
    print(f"Model saved to {output_dir}")
