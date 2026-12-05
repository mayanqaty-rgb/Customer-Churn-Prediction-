# 📊 PROJECT SUMMARY
## Customer Churn Prediction System

---

## 🎯 Project Overview

**Project Type:** Machine Learning – Customer Churn Prediction

**Objective:** Predict which customers are likely to leave a telecommunications company and identify factors associated with customer churn.

**Dataset:** IBM Telco Customer Churn Dataset

**Records:** 7,043 customers

**Original Features:** 21 columns

**Approach:** Supervised Machine Learning Classification with a 4-Agent System.

**Target Variable:** `Churn`
- No = 0 (Customer stays)
- Yes = 1 (Customer leaves)

---

## 📂 Project Deliverables

### Core Components
- [x] Complete machine-learning pipeline
- [x] Data exploration and preprocessing
- [x] Two machine-learning algorithms trained and evaluated
- [x] Four intelligent agents implemented
- [x] Interactive command-line application
- [x] Streamlit dashboard
- [x] Generated visualizations
- [x] Customer churn analytics and reports

### Main Code Files
1. `1_data_exploration_preprocessing.py` – Data exploration and preprocessing
2. `2_model_training_evaluation.py` – Model training and evaluation
3. `3_agent_system.py` – Four-agent system
4. `4_main_application.py` – Interactive application
5. `5_advanced_visualizations.py` – Advanced visualizations
6. `RUN_ALL.py` – Complete pipeline execution
7. `SETUP_CHECK.py` – Project setup verification
8. `app.py` – Streamlit dashboard
9. `requirements.txt` – Project dependencies

### Documentation
- `README.md` – Main project documentation
- `QUICK_START.md` – Setup and usage instructions
- `PROJECT_SUMMARY.md` – Project overview and results

---

## 🤖 4-Agent System Details

### Agent 1: ML Prediction Agent

**Technology:** Support Vector Machine (SVM) – selected model

**Input:** Customer information and service details.

**Output:**
- Predicted churn probability
- Churn prediction
- Customer risk classification

### Agent 2: Reasoning & Decision Agent

**Technology:** Rule-based decision system

**Input:** Machine-learning predictions and customer information.

**Output:**
- Customer risk analysis
- Identification of possible churn factors
- Retention recommendations
- Decision priority

### Agent 3: Retention Action Agent

**Technology:** Rule-based retention recommendation system

**Input:** Decisions and recommendations from the reasoning agent.

**Output:**
- Suggested retention actions
- Customer support recommendations
- Action records

The system suggests actions but does not automatically contact customers or apply offers.

### Agent 4: Reporting & Analytics Agent

**Technology:** Data analysis and reporting

**Input:** Predictions, decisions, and retention recommendations.

**Output:**
- Customer risk distribution
- Contract analysis
- Internet service analysis
- Payment method analysis
- Customer analytics reports

---

## 📊 Machine Learning Pipeline

### Stage 1: Data Collection
- **Dataset:** IBM Telco Customer Churn
- **Records:** 7,043 customers
- **Columns:** 21
- **Target:** Churn (Yes/No)

### Stage 2: Data Exploration
- Examined dataset structure.
- Analyzed customer information.
- Checked missing values.
- Studied churn distribution.
- Explored numerical and categorical features.

### Stage 3: Data Preprocessing
- Converted `TotalCharges` into numerical values.
- Handled missing values using imputation.
- Removed `customerID` from model features because it is an identifier.
- Encoded categorical variables.
- Scaled numerical features.
- Used an 80/20 stratified train-test split.

### Stage 4: Feature Preparation
- Numerical features: median imputation and StandardScaler.
- Categorical features: most-frequent imputation and OneHotEncoder.
- Generated 45 processed features.
- Used training data to fit preprocessing transformations.

### Stage 5: Model Training

**Two algorithms were trained:**

1. Logistic Regression
2. Support Vector Machine (SVM)

Both algorithms are suitable for supervised binary classification.

### Stage 6: Model Evaluation

The models were evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Confusion Matrix

### Actual Model Results

| Metric | Logistic Regression | SVM |
|---|---:|---:|
| Accuracy | 73.81% | 74.38% |
| Precision | 50.43% | 51.15% |
| Recall | 78.34% | 77.27% |
| F1-score | 61.36% | 61.55% |
| ROC-AUC | 84.15% | 82.11% |

**Selected Model:** SVM

SVM achieved the slightly higher F1-score (61.55%), while Logistic Regression achieved higher Recall and ROC-AUC.

The results show that both models can identify churn patterns, with room for further improvement.

---

## 📈 Visualizations Generated

### Data Exploration
- Customer data overview
- Churn distribution
- Customer feature analysis

### Model Evaluation
- Model performance comparison
- Confusion matrix
- ROC curves
- Evaluation metrics

### Advanced Analytics
- Customer data overview
- Correlation analysis
- Predictive insights
- Churn-related patterns

### Generated Image Files
1. `1_data_exploration.png`
2. `2_model_evaluation.png`
3. `visualization_1_data_overview.png`
4. `visualization_2_correlation_analysis.png`
5. `visualization_3_predictive_insights.png`

---

## 💾 Main Output Files

### Models and Processed Data
- `processed_data.pkl` – Processed dataset and preprocessing information.
- `trained_models.pkl` – Trained machine-learning models and related information.

### Predictions and Decisions
- `agent_predictions.csv` – Customer churn predictions.
- `agent_decisions.csv` – Customer risk decisions.
- `agent_actions.csv` – Suggested retention actions.
- `model_comparison_results.csv` – Model evaluation results.

### Analytics
- `analytics_reports.json` – Analytics generated by the agent system.

### Full Application Outputs
The interactive application can also generate:
- `full_predictions.csv`
- `full_decisions.csv`
- `full_actions.csv`
- `full_analytics_reports.json`

---

## 🎯 Important Customer Churn Factors

The system analyzes customer information such as:

- Contract type
- Customer tenure
- Monthly charges
- Total charges
- Internet service
- Payment method
- Online security
- Technical support
- Other subscribed services

The analytics results showed higher average churn probabilities among:
- Month-to-month contract customers
- Fiber optic internet customers
- Customers using electronic check payments

These are patterns in the dataset, not proof that any single factor causes churn.

---

## 🌐 Interactive Application

The project provides two ways to interact with the system.

### 1. Command-Line Application

Run:
```powershell
python 4_main_application.py
```

**Menu Options:**
1. Process a single customer.
2. Process multiple customers (sample batch).
3. Find high-risk customers.
4. Find medium-risk customers.
5. Generate full system analytics.
6. Exit.

### 2. Streamlit Dashboard

Run:
```powershell
python -m streamlit run app.py
```

Open the local address shown in the terminal:

`http://localhost:8501`

The dashboard includes customer analysis, risk information, analytics, and visualizations.

---

## 🏆 Project Achievements

### Machine Learning Requirements
1. Real-world labeled dataset.
2. Data exploration and preprocessing.
3. Feature preparation and encoding.
4. Two machine-learning algorithms.
5. Model comparison.
6. Multiple evaluation metrics.
7. Best-model selection.

### Agent System Requirements
1. ML Prediction Agent.
2. Reasoning & Decision Agent.
3. Retention Action Agent.
4. Reporting & Analytics Agent.

### Additional Features
1. Interactive command-line application.
2. Streamlit dashboard.
3. Customer risk analysis.
4. Retention recommendations.
5. Generated reports and visualizations.
6. Setup verification script.

---

## 🚀 How to Run the Project

### Complete Pipeline
```powershell
pip install -r requirements.txt
python RUN_ALL.py
```

### Interactive Application
```powershell
python 4_main_application.py
```

### Streamlit Dashboard
```powershell
python -m streamlit run app.py
```

### Setup Verification
```powershell
python SETUP_CHECK.py
```

---

## 📝 Educational Value

### Machine Learning Concepts
1. Supervised learning.
2. Binary classification.
3. Data preprocessing.
4. Missing-value imputation.
5. Feature encoding.
6. Feature scaling.
7. Train-test splitting.
8. Model comparison.
9. Classification evaluation metrics.
10. Confusion matrices and ROC-AUC.

### Software Engineering Concepts
1. Modular programming.
2. Multi-agent system design.
3. Model serialization.
4. Data reporting.
5. Interactive applications.
6. Dashboard development.
7. Error handling and validation.

---

## ✅ Final Checklist

- [x] Customer churn dataset loaded.
- [x] Data preprocessing completed.
- [x] Logistic Regression trained.
- [x] SVM trained.
- [x] Models evaluated and compared.
- [x] Best model selected.
- [x] Four agents implemented.
- [x] Interactive application tested.
- [x] Streamlit dashboard tested.
- [x] Visualizations generated.
- [x] Documentation updated.
- [x] Complete pipeline executed successfully.
- [x] Setup checks passed.

---

## 🎉 Project Status: COMPLETE

The Customer Churn Prediction System successfully combines machine learning, customer risk analysis, a four-agent architecture, retention recommendations, and interactive reporting.

**The project is ready for demonstration and presentation.**