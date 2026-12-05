# 🎯 COMPLETE EXECUTION GUIDE
## Customer Churn Prediction System

---

## 📋 Table of Contents

1. Pre-Execution Checklist
2. Installation and Setup
3. Execution Options
4. Understanding the Output
5. Troubleshooting
6. Dashboard Usage
7. Quick Reference Commands

---

## ✅ 1. Pre-Execution Checklist

Before starting, make sure you have:

- Python 3.8 or higher installed.
- The project files extracted and opened in VS Code.
- The dataset at `data\Telco-Customer-Churn.csv`.
- Access to the VS Code terminal or PowerShell.

### Verify the Setup

Run:

```powershell
python SETUP_CHECK.py
```

The setup checker verifies:
- Python version.
- Required dependencies.
- Dataset availability.
- Main Python scripts.
- Documentation files.

Expected result:

```text
ALL CHECKS PASSED
```

---

## 🔧 2. Installation and Setup

### Step 1: Open the Project Folder

In PowerShell, navigate to the project directory:

```powershell
cd "D:\Downloads\ai 12th project\ai 12th project"
```

### Step 2: Install Dependencies

Recommended:

```powershell
pip install -r requirements.txt
```

### Step 3: Verify the Setup

```powershell
python SETUP_CHECK.py
```

If the `python` command does not work, use the Anaconda interpreter:

```powershell
& "C:\Users\Hp\anaconda3\python.exe" SETUP_CHECK.py
```

---

## 🚀 3. Execution Options

### Option 1: Run the Complete Pipeline

<badge color="success">Recommended</badge>

Command:

```powershell
python RUN_ALL.py
```

This runs the main project stages:

1. Data exploration and preprocessing.
2. Machine-learning model training and evaluation.
3. Four-agent system demonstration.
4. Advanced visualization generation.

**Main outputs:**

| Stage | Main output files |
|---|---|
| Stage 1 | `processed_data.pkl`, `1_data_exploration.png` |
| Stage 2 | `trained_models.pkl`, `model_comparison_results.csv`, `2_model_evaluation.png` |
| Stage 3 | Agent CSV files and `analytics_reports.json` |
| Stage 4 | Three advanced visualization PNG files |

The complete pipeline was successfully tested and completed in approximately 68 seconds on the current setup. Execution time may vary.

### Option 2: Interactive Command-Line Application

Command:

```powershell
python 4_main_application.py
```

The application provides these options:

1. Process a single customer.
2. Process multiple customers (sample batch).
3. Find high-risk customers.
4. Find medium-risk customers.
5. Generate full system analytics.
6. Exit.

**Important:** Run `RUN_ALL.py` first so the processed data and trained models are available.

### Option 3: Run Individual Stages

Run these scripts from the project directory.

**Stage 1 – Data Exploration and Preprocessing**

```powershell
python 1_data_exploration_preprocessing.py
```

Loads the customer dataset, handles missing values, prepares features, splits the data, and saves processed data.

**Stage 2 – Model Training and Evaluation**

```powershell
python 2_model_training_evaluation.py
```

Trains Logistic Regression and SVM, compares their results, and saves the trained models.

**Stage 3 – Agent System**

```powershell
python 3_agent_system.py
```

Initializes the four agents, processes a sample of customers, and generates predictions, decisions, retention recommendations, and analytics.

**Stage 4 – Advanced Visualizations**

```powershell
python 5_advanced_visualizations.py
```

Generates three advanced visualization files.

Run the stages in order. Stages that depend on saved data or models require the earlier stages to have completed.

---

## 📊 4. Understanding the Output

### Dataset Information

- Dataset: IBM Telco Customer Churn.
- Total customers: 7,043.
- Original columns: 21.
- Target variable: `Churn`.
- `No` represents customers who stay.
- `Yes` represents customers who leave.

The project converts the target into numerical values:

- No = 0
- Yes = 1

The customer ID is excluded from the model features because it is an identifier, not a predictive feature.

### Model Evaluation

The project compares two classification algorithms.

| Metric | Logistic Regression | SVM |
|---|---:|---:|
| Accuracy | 73.81% | 74.38% |
| Precision | 50.43% | 51.15% |
| Recall | 78.34% | 77.27% |
| F1-score | 61.36% | 61.55% |
| ROC-AUC | 84.15% | 82.11% |

**Selected model: SVM**

SVM achieved the slightly higher F1-score. Logistic Regression achieved higher Recall and ROC-AUC.

These are the actual results from the completed project run, not expected or estimated results.

### Main Output Files

**Pickle files**

- `processed_data.pkl` – Stores processed data and preprocessing information.
- `trained_models.pkl` – Stores trained models and related information.

These files are used by other project scripts. Do not delete them if you want to use the interactive application without running the pipeline again.

**CSV files**

- `agent_predictions.csv` – Customer churn predictions.
- `agent_decisions.csv` – Customer risk decisions.
- `agent_actions.csv` – Retention recommendations.
- `model_comparison_results.csv` – Model performance comparison.

The interactive application can also generate:

- `full_predictions.csv`
- `full_decisions.csv`
- `full_actions.csv`
- `full_analytics_reports.json`

**JSON files**

- `analytics_reports.json` – Analytics generated by the agent system.

**PNG files**

- `1_data_exploration.png`
- `2_model_evaluation.png`
- `visualization_1_data_overview.png`
- `visualization_2_correlation_analysis.png`
- `visualization_3_predictive_insights.png`

Open these files in VS Code or with an image viewer.

---

## 🤖 5. Understanding the Four Agents

### Agent 1: ML Prediction Agent
Uses the selected SVM model to predict customer churn probability.

### Agent 2: Reasoning & Decision Agent
Analyzes the prediction and customer information to identify possible risk factors and assign a risk level.

### Agent 3: Retention Action Agent
Suggests appropriate customer retention actions based on the analysis.

### Agent 4: Reporting & Analytics Agent
Collects system results and generates customer analytics and reports.

**Note:** Retention actions are recommendations. The system does not actually contact customers or apply offers.

---

## ⚠️ 6. Troubleshooting

### Problem: Module Not Found

Example:

```text
ModuleNotFoundError: No module named 'pandas'
```

Solution:

```powershell
pip install -r requirements.txt
```

If necessary, install using the Anaconda interpreter:

```powershell
& "C:\Users\Hp\anaconda3\python.exe" -m pip install -r requirements.txt
```

### Problem: Dataset Not Found

Make sure the dataset exists at:

```text
data\Telco-Customer-Churn.csv
```

Run the setup checker:

```powershell
python SETUP_CHECK.py
```

### Problem: Processed Data Not Found

Run the complete pipeline:

```powershell
python RUN_ALL.py
```

This generates the processed data and trained models needed by the application.

### Problem: Python Command Not Found

Use:

```powershell
& "C:\Users\Hp\anaconda3\python.exe" RUN_ALL.py
```

### Problem: Permission Denied

If a CSV file is open in Excel, close it and try running the script again.

### Problem: Streamlit Visualization Error

If the dashboard reports an image-display error, check the visualization section in `app.py`. The current working version reads image files as bytes before displaying them.

---

## 🌐 7. Dashboard Usage

The project includes a Streamlit dashboard.

Run:

```powershell
python -m streamlit run app.py
```

The terminal displays a local address. Open:

```text
http://localhost:8501
```

The dashboard allows you to explore customer information, churn predictions, risk factors, analytics, and generated visualizations.

To stop the dashboard, return to the terminal and press:

```text
Ctrl + C
```

---

## 📈 8. Important Customer Churn Patterns

The completed analytics showed higher average churn probabilities among:

- Customers with month-to-month contracts.
- Customers using fiber optic internet.
- Customers paying by electronic check.

These are patterns found in the dataset. They do not prove that these characteristics cause customers to leave.

---

## 🎯 9. Quick Reference Commands

```powershell
# Verify project setup
python SETUP_CHECK.py

# Install dependencies
pip install -r requirements.txt

# Run the complete project
python RUN_ALL.py

# Run the interactive application
python 4_main_application.py

# Run the Streamlit dashboard
python -m streamlit run app.py

# Run individual stages
python 1_data_exploration_preprocessing.py
python 2_model_training_evaluation.py
python 3_agent_system.py
python 5_advanced_visualizations.py
```

---

## ✅ 10. Success Indicators

The project is working correctly when:

1. The setup checker reports that all checks passed.
2. The complete pipeline finishes successfully.
3. The processed data and trained model files are generated.
4. Model comparison results are saved.
5. Agent output files are generated.
6. Visualization PNG files are created.
7. The interactive application runs successfully.
8. The Streamlit dashboard opens and displays its pages.

---

## 🎉 Project Status: COMPLETE

The Customer Churn Prediction System combines:

- Real-world customer data.
- Data preprocessing and exploration.
- Logistic Regression and SVM.
- Model evaluation and comparison.
- A four-agent architecture.
- Customer churn risk analysis.
- Retention recommendations.
- Interactive application and dashboard.
- Analytics and visualizations.

**The project is ready for demonstration and presentation.**

---

**Related Documentation:**
- `README.md` – Main project documentation.
- `QUICK_START.md` – Quick setup instructions.
- `PROJECT_SUMMARY.md` – Project overview and results.