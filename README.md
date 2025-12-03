# Credit Risk Scoring & Loan Approval Prediction

A machine learning system for predicting loan default risk using XGBoost. The project includes synthetic data generation, preprocessing, SMOTE balancing, model training, evaluation, inference, and dashboard-ready outputs.

📌 Project Overview
This project builds an end-to-end credit risk scoring pipeline that predicts whether a loan applicant is low-risk or high-risk. It uses XGBoost for classification and includes complete tooling for data generation, preprocessing, performance visualization, and exporting dashboard data.

Key components:
XGBoost classifier for credit risk prediction
Synthetic dataset with 10,000 loan applications
SMOTE for handling class imbalance
Feature scaling with StandardScaler
Model evaluation (ROC, Confusion Matrix)
CLI-based inference for real-time predictions
Dashboard export for BI tools like Power BI/Tableau

🧠 Dataset Details
Total records: 10,000
Type: Synthetic (realistic financial correlations)

Target Variable:
0 → Low Risk / Approved
1 → High Risk / Default

Features Included
Income
CreditScore
LoanAmount
LoanTerm
EmploymentYears
RiskScore (excluded from training to avoid leakage)

🔧 Methodology
1. Preprocessing
Train–test split (80/20)
StandardScaler for normalization
SMOTE applied to balance minority class
Removal of ID and leakage features
2. Model Training
XGBoost configuration:
XGBClassifier(
    objective='binary:logistic',
    n_estimators=100,
    learning_rate=0.1,
    max_depth=5,
    random_state=42,
    eval_metric='logloss'
)
3. Evaluation Metrics
Accuracy
Precision, Recall, F1-score
Confusion Matrix
ROC-AUC
Feature Importance

📊 Visualizations
The project generates:

ROC Curve
Shows model’s ability to separate default vs non-default cases.
<img width="800" height="600" alt="roc_curve" src="https://github.com/user-attachments/assets/03bf9efd-5b84-454d-a990-93af8ade2fd0" />


Confusion Matrix
Displays prediction errors and class distribution.
Both are auto-saved in the models/ folder.
<img width="800" height="600" alt="confusion_matrix" src="https://github.com/user-attachments/assets/2d33ac30-9cc4-4250-80a3-c9d944f2d77b" />


🚀 How to Run the Project
1. Install Dependencies
pip install -r requirements.txt
2. Generate Synthetic Dataset
python src/data_generator.py
3. Train the Model
python src/train.py
4. Run Inference (single applicant prediction)
python src/inference.py ( income = 50000 , credit_score = 700 , loan_amount= 15000 , loan_term= 36 ,employment_years= 5)
5. Export Dashboard Files
python src/dashboard_export.py

📈 Business Value:
Automates loan approval risk assessment
Improves decision-making via probability-based scoring
Reduces default risk and underwriting time
Provides transparency through feature importance
Enables BI dashboards for portfolio monitoring

## Screenshots 
### 1. Tableau Dashboard Analysis
<img width="1031" height="741" alt="image" src="https://github.com/user-attachments/assets/984dc13e-0dc3-40fd-bb67-e73766869f71" />


