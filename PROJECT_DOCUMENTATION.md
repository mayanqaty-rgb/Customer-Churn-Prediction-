# Customer Churn Prediction System
## Comprehensive Project Documentation

---

## Table of Contents

1. Project Overview
2. System Architecture
3. Technology Stack
4. Dataset Description
5. Machine Learning Pipeline
6. Multi-Agent AI System
7. Web Application Features
8. File Structure and Components
9. How the System Works
10. Model Performance
11. Key Features and Capabilities
12. Future Enhancements
13. Technical Setup
14. Conclusion

---

## 1. Project Overview

### Purpose

The Customer Churn Prediction System is a machine learning application designed to identify customers who may stop using a company's services.

The system analyzes customer information, predicts the probability of churn, identifies possible risk factors, and recommends suitable customer retention actions.

### Problem Statement

Customer churn is a major challenge for subscription-based businesses.

When customers leave a company, the business may lose revenue and long-term customer relationships.

Traditional approaches often identify customers only after they have already decided to leave.

This project uses machine learning to identify customers who may be at risk earlier, allowing businesses to consider appropriate retention strategies.

### Key Objectives

- **Predict** whether a customer is likely to leave.
- **Estimate** the probability of customer churn.
- **Identify** factors associated with customer churn.
- **Classify** customers into risk levels.
- **Recommend** suitable customer retention actions.
- **Generate** reports and visualizations for business analysis.

---

## 2. System Architecture

The project uses a three-layer architecture.

### Presentation Layer

**Technology:** Streamlit

Responsibilities:
- Interactive web dashboard.
- Customer analysis.
- Churn prediction results.
- Risk-level information.
- Visualizations and reports.

### Business Logic Layer

**Technology:** Python multi-agent system

Responsibilities:
- Customer churn prediction.
- Risk analysis and decision-making.
- Retention action recommendations.
- Reporting and analytics.

### Data and Machine Learning Layer

Responsibilities:
- Customer dataset.
- Data preprocessing.
- Feature transformation.
- Trained machine learning models.
- Prediction and evaluation results.

### System Workflow

```text
        CUSTOMER DATA
              |
              v
     DATA PREPROCESSING
              |
              v
      MACHINE LEARNING
       MODEL TRAINING
              |
              v
       CHURN PREDICTION
              |
              v
       MULTI-AGENT SYSTEM
              |
       +------+------+
       |      |      |
       v      v      v
    Prediction Risk  Retention
      Agent  Analysis Actions
       |      |      |
       +------+------+
              |
              v
       REPORTING AGENT
              |
              v
      STREAMLIT DASHBOARD
```

---

## 3. Technology Stack

### Programming Language

- **Python 3.11.7** - Main programming language used in the project.

### Machine Learning and Data Processing

- **pandas** - Data manipulation and analysis.
- **NumPy** - Numerical calculations.
- **scikit-learn** - Machine learning algorithms and preprocessing.

### Machine Learning Algorithms

- Logistic Regression.
- Support Vector Machine (SVM).

### Data Preprocessing

- SimpleImputer - Handles missing values.
- StandardScaler - Scales numerical features.
- OneHotEncoder - Encodes categorical features.
- ColumnTransformer - Applies preprocessing to different feature types.

### Visualization

- matplotlib - Generates charts and visualizations.
- seaborn - Supports statistical visualizations.

### Web Application

- Streamlit - Creates the interactive web dashboard.

### Model Storage

- pickle - Saves and loads trained models and processed data.

---

## 4. Dataset Description

### Dataset Name

IBM Telco Customer Churn Dataset.

### Dataset Information

- **Number of records:** 7,043 customers.
- **Number of original columns:** 21.
- **Target variable:** Churn.
- **Problem type:** Supervised binary classification.

### Target Variable

The target variable is `Churn`.

It contains two possible values:

- **No (0):** The customer did not leave.
- **Yes (1):** The customer left.

### Dataset Features

The dataset contains customer information such as:

- Customer ID.
- Gender.
- Senior citizen status.
- Partner and dependents information.
- Tenure.
- Phone service.
- Internet service.
- Online security.
- Online backup.
- Device protection.
- Technical support.
- Streaming services.
- Contract type.
- Paperless billing.
- Payment method.
- Monthly charges.
- Total charges.

### Target Distribution

| Churn Status | Number of Customers | Percentage |
|---|---:|---:|
| No | 5,174 | 73.46% |
| Yes | 1,869 | 26.54% |
| Total | 7,043 | 100% |

The dataset is moderately imbalanced because the number of customers who stayed is greater than the number who left.

### Data Cleaning

The preprocessing stage handles:

- Missing values in `TotalCharges`.
- Conversion of `TotalCharges` into numeric format.
- Removal of `customerID` from model features because it is an identifier.
- Encoding of the target variable.
- Transformation of numerical and categorical features.

---

## 5. Machine Learning Pipeline

The project contains two main machine learning stages.

### Stage 1: Data Exploration and Preprocessing

**File:** `1_data_exploration_preprocessing.py`

#### What It Does

1. Loads the Telco Customer Churn dataset.
2. Examines dataset dimensions and columns.
3. Analyzes missing values.
4. Converts `TotalCharges` into numeric format.
5. Separates the target variable from input features.
6. Removes the customer identifier from model features.
7. Splits the dataset into training and testing sets.
8. Applies preprocessing transformations.
9. Saves the processed data.

#### Data Splitting

The dataset is divided using an 80/20 stratified split.

- Training records: 5,634.
- Testing records: 1,409.

Stratification helps preserve the original churn distribution in both sets.

#### Preprocessing Steps

**Numerical Features:**
- Missing values are handled using median imputation.
- Features are scaled using StandardScaler.

**Categorical Features:**
- Missing values are handled using most-frequent imputation.
- Categories are transformed using OneHotEncoder.

The preprocessing transformations are fitted on the training data and then applied to the testing data.

#### Output

- `processed_data.pkl` - Stores processed data, preprocessing information, feature names, and dataset information needed by later stages.
- `1_data_exploration.png` - Data exploration visualization.

---

### Stage 2: Model Training and Evaluation

**File:** `2_model_training_evaluation.py`

#### Algorithms Used

The project trains and compares two supervised machine learning algorithms.

**1. Logistic Regression**

Logistic Regression is a classification algorithm used to estimate the probability that a customer belongs to a particular class.

In this project, it predicts whether a customer is likely to churn or stay.

**2. Support Vector Machine (SVM)**

SVM is a supervised learning algorithm that separates classes by finding a decision boundary.

The project uses an RBF kernel to model potentially nonlinear relationships.

#### Evaluation Metrics

The models are evaluated using:

- Accuracy.
- Precision.
- Recall.
- F1-score.
- ROC-AUC.
- Confusion Matrix.

These metrics provide different ways to understand model performance.

#### Model Selection

The models are compared using their evaluation results.

The SVM model is selected as the main model because it achieved a slightly higher F1-score.

However, Logistic Regression achieved higher recall and ROC-AUC, so both models provide useful comparisons.

#### Outputs

- `trained_models.pkl` - Stores the trained models and related preprocessing information.
- `model_comparison_results.csv` - Stores the comparison metrics.
- `2_model_evaluation.png` - Displays model evaluation results.

---

## 6. Multi-Agent AI System

**File:** `3_agent_system.py`

The project uses four specialized agents. Each agent has a specific responsibility within the customer churn workflow.

### Agent 1: ML Prediction Agent

**Role:** Predicts customer churn.

#### How It Works

1. Receives customer information.
2. Uses the saved preprocessing pipeline.
3. Processes the customer features.
4. Applies the trained machine learning model.
5. Returns the predicted churn class and probability.

#### Prediction Results

- Churn: The customer is predicted to leave.
- No Churn: The customer is predicted to stay.
- Churn Probability: Estimated probability between 0 and 100%.

### Agent 2: Reasoning and Decision Agent

**Role:** Analyzes prediction results and determines customer risk levels.

#### How It Works

1. Receives the prediction from Agent 1.
2. Examines customer information.
3. Identifies possible churn-related factors.
4. Assigns a risk category.
5. Determines the priority of retention recommendations.

#### Risk Categories

- **HIGH:** High estimated churn risk.
- **MEDIUM:** Moderate estimated churn risk.
- **LOW:** Lower estimated churn risk.

These categories are used to organize customers according to their predicted risk.

### Agent 3: Retention Action Agent

**Role:** Recommends actions that may help retain customers.

#### Example Recommendations

Depending on the customer's circumstances, the system may recommend:

- Reviewing the customer's current contract.
- Offering suitable contract options.
- Providing technical support.
- Reviewing monthly charges.
- Explaining available service benefits.
- Following up with customers who have elevated churn risk.

The agent generates recommendations and action records. It does not automatically contact customers or apply real offers.

### Agent 4: Reporting and Analytics Agent

**Role:** Generates customer-level and system-wide reports.

#### Responsibilities

- Analyzes customer predictions.
- Calculates risk distributions.
- Examines churn patterns.
- Compares customer groups.
- Generates analytics reports.
- Saves results in CSV and JSON formats.

#### Example Analytics

The system analyzes churn probability across categories such as:

- Contract type.
- Internet service.
- Payment method.
- Customer risk level.

---

## 7. Web Application Features

**File:** `app.py`

The project includes a Streamlit dashboard that allows users to interact with the Customer Churn Prediction System.

### Customer Analysis

**Purpose:** Analyze an individual customer.

The user enters a customer ID, and the system displays relevant information, including:

- Customer information.
- Contract type.
- Tenure.
- Monthly charges.
- Predicted churn probability.
- Risk level.
- Possible churn factors.
- Retention recommendations.

### Churn Prediction

The application uses the trained model to estimate whether a customer is likely to leave.

The result includes a churn prediction and its estimated probability.

### Risk Analysis

Customers are organized into risk categories:

- High Risk.
- Medium Risk.
- Low Risk.

This makes it easier to identify customers who may need attention.

### Analytics

The dashboard provides information about customer churn patterns and risk distribution.

It helps users understand how churn relates to different customer characteristics.

### Visualizations

The application includes visual information to make prediction results and customer patterns easier to understand.

---

## 8. File Structure and Components

### Core Project Files

```text
1_data_exploration_preprocessing.py
|-- Loads the dataset
|-- Explores customer information
|-- Cleans and preprocesses data
|-- Splits training and testing data
`-- Saves processed_data.pkl

2_model_training_evaluation.py
|-- Loads processed data
|-- Trains Logistic Regression
|-- Trains SVM
|-- Evaluates both models
|-- Compares performance
`-- Saves trained_models.pkl

3_agent_system.py
|-- MLPredictionAgent
|-- ReasoningDecisionAgent
|-- RetentionActionAgent
`-- ReportingAnalyticsAgent

4_main_application.py
|-- Interactive command-line application
|-- Processes individual customers
|-- Analyzes customer risk groups
`-- Generates analytics

5_advanced_visualizations.py
`-- Generates additional PNG visualizations

app.py
`-- Streamlit web dashboard

RUN_ALL.py
`-- Executes the complete project pipeline

SETUP_CHECK.py
`-- Checks project setup and required files
```

### Important Support Files

```text
requirements.txt
`-- Python dependencies

README.md
`-- Main project introduction and instructions

QUICK_START.md
`-- Beginner-friendly setup guide

PROJECT_SUMMARY.md
`-- Summary of project components and results

EXECUTION_GUIDE.md
`-- Instructions for executing the project

PROJECT_DOCUMENTATION.md
`-- Comprehensive project documentation
```

### Generated Files

| File | Purpose |
|---|---|
| `processed_data.pkl` | Processed dataset and preprocessing information |
| `trained_models.pkl` | Saved trained models |
| `model_comparison_results.csv` | Model comparison results |
| `agent_predictions.csv` | Agent prediction records |
| `agent_decisions.csv` | Agent decision records |
| `agent_actions.csv` | Retention recommendation records |
| `analytics_reports.json` | Analytics reports |
| `full_predictions.csv` | Full customer prediction results |
| `full_decisions.csv` | Full customer decision results |
| `full_actions.csv` | Full customer action recommendations |
| `full_analytics_reports.json` | Full analytics results |

The project also generates PNG visualizations during execution.

---

## 9. How the System Works

### Step 1: Initial Setup

The user runs:

```powershell
python SETUP_CHECK.py
```

This checks whether the required environment, dependencies, scripts, and dataset are available.

### Step 2: Execute the Complete Pipeline

The user runs:

```powershell
python RUN_ALL.py
```

The master script executes the main stages:

```text
Stage 1: Data Exploration and Preprocessing
                    |
                    v
Stage 2: Model Training and Evaluation
                    |
                    v
Stage 3: Multi-Agent System
                    |
                    v
Stage 4: Advanced Visualizations
```

### Step 3: Run the Interactive Application

The command-line application can be started using:

```powershell
python 4_main_application.py
```

The user can select from the available menu:

1. Process Single Customer.
2. Process Multiple Customers (Sample).
3. Find High-Risk Customers.
4. Find Medium-Risk Customers.
5. Generate Full System Analytics.
6. Exit.

### Step 4: Run the Web Dashboard

The Streamlit application can be started using:

```powershell
python -m streamlit run app.py
```

The dashboard opens in a web browser.

### Step 5: Analyze Customers

The system processes customer information, predicts churn probability, assigns a risk level, and provides retention recommendations.

### Step 6: Generate Reports

The system saves prediction results, decisions, recommendations, and analytics in CSV and JSON files.

---

## 10. Model Performance

The models were evaluated using the testing dataset containing 1,409 customers.

### Model Comparison

| Metric | Logistic Regression | SVM |
|---|---:|---:|
| Accuracy | 73.81% | 74.38% |
| Precision | 50.43% | 51.15% |
| Recall | 78.34% | 77.27% |
| F1-score | 61.36% | 61.55% |
| ROC-AUC | 84.15% | 82.11% |

### Selected Model: Support Vector Machine

SVM was selected because it achieved the slightly higher F1-score.

However, Logistic Regression achieved higher recall and ROC-AUC.

This means the models have different strengths, and the comparison helps explain why choosing a model depends on the evaluation metric.

### SVM Confusion Matrix

```text
                 Predicted
                 No       Yes

Actual No        759      276
Actual Yes        85      289
```

### Understanding the Results

- **True Negatives (759):** Customers who stayed and were correctly predicted to stay.
- **False Positives (276):** Customers predicted to churn who actually stayed.
- **False Negatives (85):** Customers who churned but were predicted to stay.
- **True Positives (289):** Customers who churned and were correctly predicted to churn.

### Why Recall and F1-score Matter

Accuracy alone does not provide a complete picture of model performance.

Recall is important because the business may want to identify as many customers who will churn as possible.

F1-score balances precision and recall, making it useful when comparing models on this dataset.

---

## 11. Key Features and Capabilities

### 1. Customer Churn Prediction

Uses machine learning to estimate whether customers may leave.

### 2. Probability Estimation

Provides a churn probability for each analyzed customer.

### 3. Customer Risk Classification

Organizes customers into high, medium, and low-risk categories.

### 4. Customer Factor Analysis

Examines customer characteristics associated with churn risk.

### 5. Retention Recommendations

Suggests possible actions that businesses can consider to improve customer retention.

### 6. Multi-Agent Architecture

Separates prediction, reasoning, recommendations, and reporting into specialized components.

### 7. Model Comparison

Evaluates Logistic Regression and SVM using multiple classification metrics.

### 8. Data Visualization

Generates charts that help explain the dataset and model results.

### 9. Interactive Applications

Provides both a command-line application and a Streamlit dashboard.

### 10. Analytics and Reporting

Saves prediction and analysis results for further examination.

---

## 12. Future Enhancements

The following improvements could be added in future versions:

1. **More Machine Learning Algorithms**
   - Experiment with additional classification algorithms.
   - Compare their performance with the existing models.

2. **Customer History Tracking**
   - Store historical customer predictions.
   - Compare changes in customer risk over time.

3. **Improved Retention Recommendations**
   - Develop more detailed recommendations based on customer characteristics.

4. **Business Integration**
   - Connect the application to a company's customer database or CRM system.

5. **Email Notifications**
   - Notify authorized business staff about customers with elevated churn risk.

6. **Advanced Analytics**
   - Add more detailed customer segmentation and trend analysis.

7. **Model Improvement**
   - Experiment with feature selection and hyperparameter tuning.
   - Evaluate performance on additional customer datasets.

---

## 13. Technical Setup

### System Requirements

- **Operating System:** Windows, macOS, or Linux.
- **Python:** Python 3.8 or higher.
- **Recommended RAM:** 4 GB or more.
- **Storage:** Enough space for the project files, dataset, and generated outputs.

### Installation

Install the required packages using:

```powershell
pip install -r requirements.txt
```

### Execute the Project

Run the complete pipeline:

```powershell
python RUN_ALL.py
```

Run the command-line application:

```powershell
python 4_main_application.py
```

Run the Streamlit dashboard:

```powershell
python -m streamlit run app.py
```

### Dataset Location

The dataset should be available at:

```text
data/Telco-Customer-Churn.csv
```

### Installed Main Dependencies

The project uses:

```text
pandas==2.0.3
numpy==1.24.3
matplotlib==3.7.2
seaborn==0.12.2
scikit-learn==1.3.0
streamlit
```

---

## 14. Conclusion

The Customer Churn Prediction System combines machine learning, data preprocessing, a multi-agent architecture, and an interactive dashboard to analyze customer churn.

The project:

- Uses the IBM Telco Customer Churn dataset containing 7,043 customer records.
- Applies data cleaning and preprocessing techniques.
- Trains and compares Logistic Regression and Support Vector Machine models.
- Evaluates model performance using multiple classification metrics.
- Uses four specialized agents for prediction, reasoning, retention recommendations, and reporting.
- Provides a command-line application and Streamlit dashboard.
- Generates reports and visualizations to support customer analysis.

The system demonstrates how machine learning can help businesses identify customers who may leave and make more informed customer retention decisions.

---

**Project:** Customer Churn Prediction System  
**Dataset:** IBM Telco Customer Churn Dataset  
**Framework:** Python, scikit-learn, Streamlit  
**Main Models:** Logistic Regression and Support Vector Machine  
**Architecture:** Four-Agent AI System