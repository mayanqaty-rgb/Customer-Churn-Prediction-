# DETAILED TRAINING REPORT
## Customer Churn Prediction System

**Dataset:** IBM Telco Customer Churn Dataset  
**Best Model by F1-score:** Support Vector Machine (SVM)  
**Training Environment:** Python 3.11.7

---

## 1. Dataset Information

- **Total Samples:** 7,043 customers
- **Original Columns:** 21
- **Training Samples:** 5,634 (80%)
- **Testing Samples:** 1,409 (20%)
- **Original Input Features:** 19 (excluding customerID and Churn)
- **Processed Features:** 45
- **Target Classes:** 2 (No Churn, Churn)

### Target Variable

The target variable is `Churn`.

- **No (0):** Customer stayed with the company.
- **Yes (1):** Customer left the company.

### Original Dataset Class Distribution

| Churn Status | Number of Customers | Percentage |
|---|---:|---:|
| No | 5,174 | 73.46% |
| Yes | 1,869 | 26.54% |
| Total | 7,043 | 100% |

The dataset is moderately imbalanced because more customers stayed than left.

A stratified train-test split was used to preserve the target-class distribution in both sets.

---

## 2. Data Preprocessing

The preprocessing process prepares customer information for machine learning.

### Data Cleaning

The following steps were performed:

1. Loaded the IBM Telco Customer Churn dataset.
2. Examined the dataset structure and missing values.
3. Converted `TotalCharges` into numeric format.
4. Handled 11 blank values in `TotalCharges`.
5. Removed `customerID` from the model input features because it is an identifier.
6. Encoded the target variable:
   - No = 0
   - Yes = 1
7. Separated input features from the target variable.

### Feature Processing

The original input features include:

- Gender.
- SeniorCitizen.
- Partner.
- Dependents.
- Tenure.
- PhoneService.
- MultipleLines.
- InternetService.
- OnlineSecurity.
- OnlineBackup.
- DeviceProtection.
- TechSupport.
- StreamingTV.
- StreamingMovies.
- Contract.
- PaperlessBilling.
- PaymentMethod.
- MonthlyCharges.
- TotalCharges.

### Numerical Feature Processing

Numerical features are processed using:

1. **SimpleImputer:** Replaces missing values using the median.
2. **StandardScaler:** Standardizes numerical features.

The scaling formula is:

```text
scaled_value = (value - mean) / standard_deviation
```

### Categorical Feature Processing

Categorical features are processed using:

1. **SimpleImputer:** Replaces missing values using the most frequent value.
2. **OneHotEncoder:** Converts categories into numerical columns.

### ColumnTransformer

A ColumnTransformer combines the numerical and categorical preprocessing steps into one pipeline.

The final processed dataset contains **45 features**.

Importantly, preprocessing is fitted using training data only and then applied to the testing data. This helps prevent data leakage.

### Output

`processed_data.pkl`

This file stores processed data, the preprocessing pipeline, feature names, and other information needed by the next stages.

---

## 3. Machine Learning Algorithms

The project uses two supervised machine learning classification algorithms.

### 3.1 Logistic Regression

**Algorithm Type:** Supervised Classification.

Logistic Regression estimates the probability that a customer belongs to a particular class.

In this project, it predicts whether a customer is likely to:

- Stay with the company.
- Leave the company.

The model produces a probability that can be used to understand the customer's estimated churn risk.

### 3.2 Support Vector Machine (SVM)

**Algorithm Type:** Supervised Classification.

SVM separates data into different classes by finding a decision boundary.

The project uses:

- **Kernel:** RBF (Radial Basis Function).
- **Probability:** Enabled.
- **Class Weight:** Balanced.

The RBF kernel allows the model to represent nonlinear relationships between customer characteristics and churn.

Balanced class weights help account for the difference between the number of customers who stayed and the number who left.

---

## 4. Model Performance Comparison

Both models were evaluated using the same testing dataset.

### Complete Performance Metrics

| Metric | Logistic Regression | SVM |
|---|---:|---:|
| Accuracy | 73.81% | 74.38% |
| Precision | 50.43% | 51.15% |
| Recall | 78.34% | 77.27% |
| F1-score | 61.36% | 61.55% |
| ROC-AUC | 84.15% | 82.11% |

### Understanding the Evaluation Metrics

**Accuracy**

Measures the percentage of all predictions that were correct.

**Precision**

Measures how many customers predicted to churn actually churned.

**Recall**

Measures how many actual churned customers were correctly identified by the model.

**F1-score**

Combines precision and recall into one metric.

**ROC-AUC**

Measures how well the model distinguishes between customers who churn and customers who stay across different classification thresholds.

### Model Selection

SVM was selected as the main model because it achieved the slightly higher F1-score:

- SVM: 61.55%.
- Logistic Regression: 61.36%.

However, Logistic Regression achieved higher recall and ROC-AUC.

Therefore, the two models have different strengths, and the selected model depends on the evaluation metric.

### Output Files

- `trained_models.pkl` - Stores the trained models and related preprocessing information.
- `model_comparison_results.csv` - Stores model comparison metrics.
- `2_model_evaluation.png` - Visualizes model evaluation results.

---

## 5. SVM Confusion Matrix

The SVM confusion matrix on the test dataset is:

```text
                 Predicted
                 No       Yes

Actual No        759      276
Actual Yes        85      289
```

### Confusion Matrix Explanation

- **True Negatives (759):** Customers who stayed and were correctly predicted to stay.
- **False Positives (276):** Customers predicted to churn who actually stayed.
- **False Negatives (85):** Customers who churned but were predicted to stay.
- **True Positives (289):** Customers who churned and were correctly predicted to churn.

The confusion matrix helps explain the types of correct and incorrect predictions made by the model.

---

## 6. Training Process

### Step-by-Step Training Flow

**Step 1: Data Loading**

- Loaded 7,043 customer records.
- Loaded 21 original dataset columns.
- Identified `Churn` as the target variable.

**Step 2: Data Cleaning**

- Converted `TotalCharges` into numeric format.
- Handled missing values.
- Removed the customer identifier from input features.

**Step 3: Data Preprocessing**

- Separated numerical and categorical features.
- Applied median imputation and StandardScaler to numerical features.
- Applied most-frequent imputation and OneHotEncoder to categorical features.
- Created 45 processed features.

**Step 4: Data Splitting**

- Training data: 5,634 records.
- Testing data: 1,409 records.
- Used an 80/20 stratified split.

**Step 5: Model Training**

Trained two algorithms:

1. Logistic Regression.
2. Support Vector Machine.

**Step 6: Model Evaluation**

Evaluated both models using:

- Accuracy.
- Precision.
- Recall.
- F1-score.
- ROC-AUC.
- Confusion Matrix.

**Step 7: Model Selection**

Selected SVM based on its slightly higher F1-score.

**Step 8: Model Saving**

Saved the trained models and preprocessing information in `trained_models.pkl`.

---

## 7. Customer Churn Analysis

The system also analyzes churn patterns across different customer groups.

The analytics examine factors such as:

- Contract type.
- Internet service.
- Payment method.
- Customer tenure.
- Monthly charges.
- Predicted churn probability.

### Examples of Observed Patterns

The project analytics showed the following average predicted churn probabilities:

| Customer Group | Average Predicted Churn Probability |
|---|---:|
| Month-to-month contracts | 41.86% |
| One-year contracts | 9.60% |
| Two-year contracts | 6.88% |
| Fiber optic internet | 40.15% |
| DSL internet | 21.29% |
| No internet service | 7.96% |
| Electronic check payment | 43.10% |

These values are average model-predicted probabilities for the analyzed groups. They are not the same as the actual churn percentages.

The patterns help identify customer groups that may deserve further business analysis.

---

## 8. How Predictions Work

### Example Prediction Process

**Step 1: Customer Information**

The system receives customer information, such as:

```text
Customer ID: 7590-VHVEG
Contract: Month-to-month
Tenure: 1 month
Monthly Charges: 29.85
```

**Step 2: Data Preprocessing**

The customer information is transformed using the saved preprocessing pipeline.

The pipeline handles missing values, scales numerical features, and encodes categorical features.

**Step 3: Machine Learning Prediction**

The processed customer information is passed to the trained SVM model.

**Step 4: Probability Estimation**

The model estimates the probability that the customer will churn.

**Step 5: Risk Classification**

The system uses the predicted probability to assign a risk category:

- HIGH.
- MEDIUM.
- LOW.

**Step 6: Retention Recommendations**

The multi-agent system analyzes the prediction and generates suitable customer retention recommendations.

---

## 9. Feature Analysis

The project analyzes customer characteristics to understand patterns associated with churn.

Examples include:

1. **Contract Type:** Customers with month-to-month contracts may have different churn patterns from customers with longer contracts.
2. **Tenure:** The length of time a customer has stayed with the company.
3. **Monthly Charges:** The amount charged to the customer each month.
4. **Internet Service:** The type of internet service used.
5. **Payment Method:** The method used to pay for services.
6. **Technical Support:** Whether the customer has technical support services.

These are customer characteristics examined by the system. They should not be treated as proven causal explanations for churn.

---

## 10. Model Storage and Deployment

### Model File

- **Filename:** `trained_models.pkl`
- **Serialization:** Python pickle.
- **Purpose:** Saves trained models and related preprocessing information.

### Processed Data File

- **Filename:** `processed_data.pkl`
- **Purpose:** Stores processed data and preprocessing information for later stages.

### Application Integration

The trained model is used by:

- `3_agent_system.py` - Multi-agent prediction and analysis.
- `4_main_application.py` - Interactive command-line application.
- `app.py` - Streamlit web dashboard.

---

## 11. Technical Specifications

### Software Environment

- **Python Version:** 3.11.7.
- **Training Platform:** CPU-based.
- **Machine Learning Library:** scikit-learn 1.3.0.
- **Data Processing:** pandas and NumPy.
- **Visualization:** matplotlib and seaborn.
- **Application Framework:** Streamlit.

### Main Dependencies

```text
pandas==2.0.3
numpy==1.24.3
matplotlib==3.7.2
seaborn==0.12.2
scikit-learn==1.3.0
streamlit
```

### Execution

Run the complete training and processing pipeline:

```powershell
python RUN_ALL.py
```

Run the interactive command-line application:

```powershell
python 4_main_application.py
```

Run the web dashboard:

```powershell
python -m streamlit run app.py
```

---

## 12. Conclusion

The Customer Churn Prediction System demonstrates how supervised machine learning can be used to analyze customer behavior and estimate the likelihood of customer churn.

The training process:

- Uses 7,043 customer records.
- Applies data cleaning and preprocessing.
- Creates 45 processed features.
- Trains Logistic Regression and SVM.
- Evaluates both models using multiple classification metrics.
- Selects SVM based on its F1-score.
- Integrates the trained models into a four-agent system.
- Provides customer analysis, retention recommendations, and reporting.

The project demonstrates a complete machine learning workflow, from raw customer data to model evaluation and an interactive prediction application.

---

**End of Training Report**

**Project:** Customer Churn Prediction System  
**Dataset:** IBM Telco Customer Churn Dataset  
**Main Algorithms:** Logistic Regression and Support Vector Machine  
**Selected Model:** Support Vector Machine (SVM)  
**Architecture:** Four-Agent AI System