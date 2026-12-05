# Customer Churn Prediction System

## 1. Project Overview

A Machine Learning project that predicts whether a telecommunications customer is likely to leave the company (churn).

The system uses two Machine Learning algorithms and a four-agent system to analyze customer information, estimate churn probability, identify risk factors, and suggest customer retention actions.

It also includes an interactive Streamlit dashboard for exploring customer data, viewing predictions, and analyzing results.

## 2. Problem Statement

Telecommunications companies need to identify customers who may leave their services.

This project helps companies to:

- Predict customers who are likely to leave.
- Identify customers with high or medium churn risk.
- Understand factors associated with customer churn.
- Support customer retention decisions.
- Analyze customer behavior and prediction results.

## 3. Dataset

**Dataset:** IBM Telco Customer Churn Dataset

**Number of records:** 7,043 customers

**Number of original columns:** 21

**Target variable:** `Churn`

The target has two possible values:

- `No`: Customer stayed.
- `Yes`: Customer left.

### Main Dataset Features

- Customer information: Gender, Senior Citizen, Partner, Dependents.
- Services: Phone Service, Internet Service, Online Security, Tech Support.
- Contract information: Contract, Payment Method, Paperless Billing.
- Financial information: Monthly Charges, Total Charges.
- Customer relationship: Tenure.

The `customerID` column is excluded from model training because it is an identifier, not a predictive feature.

## 4. Four-Agent System Architecture

### Agent 1: ML Prediction Agent

**Purpose:** Predicts whether a customer is likely to leave.

**Responsibilities:**
- Loads the trained Machine Learning model.
- Processes customer information.
- Calculates churn probability.
- Assigns a customer risk level.

### Agent 2: Reasoning & Decision Agent

**Purpose:** Analyzes predictions and identifies possible churn risk factors.

**Responsibilities:**
- Identifies customer risk factors.
- Analyzes contract type and customer tenure.
- Examines services and payment methods.
- Suggests suitable retention actions.

### Agent 3: Customer Retention Action Agent

**Purpose:** Generates suggested actions to help retain at-risk customers.

**Examples:**
- Contact the customer to understand their needs.
- Review available service packages.
- Offer suitable additional services.

These are suggested actions, not actions automatically performed on real customers.

### Agent 4: Reporting & Analytics Agent

**Purpose:** Analyzes customer predictions and generates reports.

**Responsibilities:**
- Generates customer risk distribution reports.
- Analyzes customer segments.
- Summarizes system analytics.
- Produces reports for the dashboard.

## 5. Machine Learning Algorithms

The project uses two supervised Machine Learning classification algorithms.

### Logistic Regression

- Used for binary classification.
- Predicts the probability of customer churn.
- Provides a baseline model for comparison.

### Support Vector Machine (SVM)

- Used for binary classification.
- Identifies patterns that help distinguish customers who stay from customers who leave.
- Uses an RBF kernel.

Both models are trained and evaluated using the same training and testing datasets.

## 6. Data Preprocessing

The preprocessing stage includes:

1. Loading the customer dataset.
2. Checking missing values.
3. Converting `TotalCharges` into numeric values.
4. Encoding the target variable.
5. Separating customer features from the target.
6. Splitting the dataset into training and testing sets (80/20).
7. Encoding categorical features.
8. Scaling numerical features.
9. Preparing the data for Machine Learning.

The final processed dataset contains 45 features.

## 7. Model Evaluation

The models are evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Confusion Matrix
- ROC Curve

### Actual Model Results

| Metric | Logistic Regression | SVM |
|---|---:|---:|
| Accuracy | 73.81% | 74.38% |
| Precision | 50.43% | 51.15% |
| Recall | 78.34% | 77.27% |
| F1-score | 61.36% | 61.55% |
| ROC-AUC | 84.15% | 82.11% |

**Best model:** SVM, based on its slightly higher F1-score.

These results are based on the project's executed train-test evaluation.

## 8. Project Structure

```text
ai 12th project/
│
├── data/
│   └── Telco-Customer-Churn.csv
│
├── 1_data_exploration_preprocessing.py
├── 2_model_training_evaluation.py
├── 3_agent_system.py
├── 4_main_application.py
├── 5_advanced_visualizations.py
├── RUN_ALL.py
├── SETUP_CHECK.py
├── app.py
├── requirements.txt
└── README.md
```

## 9. Installation and Setup

### Requirements

- Python 3.8 or higher
- pip package manager

### Install Dependencies

```powershell
pip install -r requirements.txt
```

### Verify the Setup

```powershell
python SETUP_CHECK.py
```

Make sure the dataset is available in the `data` folder.

## 10. How to Run the Project

### Option 1: Run the Complete Machine Learning Pipeline

```powershell
python RUN_ALL.py
```

This executes:

1. Data exploration and preprocessing.
2. Model training and evaluation.
3. Four-agent system demonstration.
4. Advanced visualizations.

### Option 2: Start the Interactive Application

```powershell
python 4_main_application.py
```

This provides an interactive menu for processing individual customers, analyzing multiple customers, finding at-risk customers, and generating analytics.

### Option 3: Start the Streamlit Dashboard

```powershell
python -m streamlit run app.py
```

The dashboard includes:

1. Dashboard
2. Customer Analysis
3. Predict New Customer
4. Find At-Risk Customers
5. System Analytics
6. ML Models & Performance
7. Visualizations

## 11. Generated Output Files

### Data and Models

- `processed_data.pkl`: Stores processed customer data.
- `trained_models.pkl`: Stores trained Machine Learning models and evaluation results.

### Model Results

- `model_comparison_results.csv`: Compares Logistic Regression and SVM.

### Agent Reports

- `agent_predictions.csv`
- `agent_decisions.csv`
- `agent_actions.csv`
- `analytics_reports.json`

### Visualizations

- `1_data_exploration.png`
- `2_model_evaluation.png`
- `visualization_1_data_overview.png`
- `visualization_2_correlation_analysis.png`
- `visualization_3_predictive_insights.png`

## 12. Project Technologies

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Streamlit

## 13. Project Highlights

- Real-world telecommunications customer dataset.
- 7,043 customer records.
- Complete data preprocessing pipeline.
- Two Machine Learning algorithms.
- Model performance comparison.
- Four-agent architecture.
- Customer churn probability prediction.
- Customer risk classification.
- Suggested customer retention actions.
- Interactive Streamlit dashboard.
- Data analysis and visualizations.

## 14. Conclusion

The Customer Churn Prediction System demonstrates how Machine Learning can help telecommunications companies identify customers who may leave their services.

By combining Logistic Regression, SVM, a four-agent architecture, and an interactive dashboard, the project provides customer churn predictions, risk analysis, and suggested retention actions.

**Project Type:** Machine Learning Classification Project  
**Domain:** Telecommunications  
**Target:** Customer Churn Prediction  
**Algorithms:** Logistic Regression and SVM