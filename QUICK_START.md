# 🚀 QUICK START GUIDE

## Customer Churn Prediction System

### ⚡ Fast Setup (3 Steps)

#### Step 1: Install Dependencies
```powershell
pip install -r requirements.txt
```

#### Step 2: Run the Complete Pipeline
```powershell
python RUN_ALL.py
```

#### Step 3: Open the Interactive Application
```powershell
python 4_main_application.py
```

To open the Streamlit dashboard instead:
```powershell
python -m streamlit run app.py
```
Then open `http://localhost:8501` in your browser.

---

## 📋 What You'll Get

### 🤖 4 Intelligent Agents
1. **ML Prediction Agent** – Predicts customer churn probability.
2. **Reasoning Agent** – Analyzes churn risk and important factors.
3. **Retention Action Agent** – Suggests customer retention actions.
4. **Analytics Agent** – Generates reports and analytics.

### 📊 Complete ML Pipeline
- Data exploration and preprocessing
- Missing-value handling and feature encoding
- Logistic Regression and Support Vector Machine (SVM) training
- Model comparison and best-model selection
- Performance evaluation using Accuracy, Precision, Recall, F1-score, and ROC-AUC

### 📈 Visualizations Generated
- Customer data exploration
- Model evaluation
- Customer data overview
- Correlation analysis
- Predictive insights

### 📁 Main Output Files
- `processed_data.pkl` – Processed customer data.
- `trained_models.pkl` – Trained machine-learning models.
- `model_comparison_results.csv` – Model performance comparison.
- `agent_predictions.csv` – Customer churn predictions.
- `agent_decisions.csv` – Risk decisions.
- `agent_actions.csv` – Retention recommendations.
- `analytics_reports.json` – System analytics.
- PNG files – Generated visualizations.

---

## 🎯 Individual Script Functions

### 1️⃣ Data Exploration and Preprocessing
```powershell
python 1_data_exploration_preprocessing.py
```
- Loads the Telco Customer Churn dataset.
- Analyzes 7,043 customer records.
- Handles missing values in `TotalCharges`.
- Separates customer information from the target.
- Encodes categorical features and scales numerical features.
- Splits the data into training and testing sets.
- Generates data exploration visualizations.

### 2️⃣ Model Training and Evaluation
```powershell
python 2_model_training_evaluation.py
```
- Trains Logistic Regression and SVM.
- Compares model performance.
- Calculates Accuracy, Precision, Recall, F1-score, and ROC-AUC.
- Generates model evaluation visualizations.
- Selects the best model based on F1-score.

### 3️⃣ Agent System
```powershell
python 3_agent_system.py
```
- Processes a sample of customers.
- Generates churn predictions.
- Analyzes customer risk factors.
- Suggests retention actions.
- Generates analytics reports.

### 4️⃣ Interactive Application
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

### 5️⃣ Advanced Visualizations
```powershell
python 5_advanced_visualizations.py
```
- Creates three advanced visualization files.
- Shows customer data patterns.
- Displays correlation analysis.
- Explores predictive insights.

---

## 💡 Sample Usage

### Process a Specific Customer
```powershell
python 4_main_application.py
```
Choose option **1**, then enter a customer ID, for example:
```text
7590-VHVEG
```

The application displays:
- Customer information
- Predicted churn probability
- Churn risk level
- Important risk factors
- Suggested retention actions

### Find High-Risk Customers
In the interactive application, choose option **3**.

### Find Medium-Risk Customers
In the interactive application, choose option **4**.

### Generate Complete Analytics
In the interactive application, choose option **5**.

The application analyzes all 7,043 customers and generates full analytics output files.

---

## 🔍 Understanding the Output

### Churn Risk Levels
- **HIGH** – Higher predicted probability of customer churn.
- **MEDIUM** – Moderate predicted probability of customer churn.
- **LOW** – Lower predicted probability of customer churn.

The application uses its configured probability thresholds to assign these risk levels.

### Model Evaluation

The completed project produced these results:

| Metric | Logistic Regression | SVM |
|---|---:|---:|
| Accuracy | 73.81% | 74.38% |
| Precision | 50.43% | 51.15% |
| Recall | 78.34% | 77.27% |
| F1-score | 61.36% | 61.55% |
| ROC-AUC | 84.15% | 82.11% |

SVM achieved a slightly higher F1-score and was selected as the best model. Logistic Regression achieved higher Recall and ROC-AUC.

### Retention Recommendations
The system suggests actions based on customer risk factors, such as:
- Reviewing month-to-month contracts.
- Offering suitable contract options.
- Reviewing customer service needs.
- Considering payment-method patterns.
- Providing appropriate retention offers.

These are recommendations generated by the system; it does not automatically contact customers or apply offers.

---

## ⚠️ Common Issues

### "Module not found" error
Run:
```powershell
pip install -r requirements.txt
```

### "File not found" error
Make sure the terminal is in the project directory:
```powershell
cd "D:\Downloads\ai 12th project\ai 12th project"
```

### Dataset not found
Make sure this file exists:
```text
data\Telco-Customer-Churn.csv
```

### Python command not found
Use the Anaconda Python interpreter:
```powershell
& "C:\Users\Hp\anaconda3\python.exe" RUN_ALL.py
```

---

## 🎉 Success Indicators

The project is working when:
- All pipeline stages complete successfully.
- `processed_data.pkl` and `trained_models.pkl` are generated.
- Model comparison results are saved.
- Agent output files are generated.
- PNG visualizations are created.
- The interactive application and dashboard open successfully.

---

## Quick Command Reference

```powershell
# Install dependencies
pip install -r requirements.txt

# Run the complete pipeline
python RUN_ALL.py

# Open the interactive application
python 4_main_application.py

# Open the Streamlit dashboard
python -m streamlit run app.py
```

**Your Customer Churn Prediction System is ready!**