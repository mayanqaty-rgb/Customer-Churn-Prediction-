
"""
Stage 1: Data Exploration and Preprocessing
Customer Churn Prediction System
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import warnings

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

warnings.filterwarnings('ignore')

# Set visualization style
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (12, 6)

# Project folder
BASE_DIR = Path(__file__).resolve().parent

print("=" * 80)
print("STAGE 1: CUSTOMER CHURN DATA EXPLORATION AND PREPROCESSING")
print("=" * 80)


# ============================================================================
# 1. LOAD DATA
# ============================================================================

print("\n1. Loading Dataset...")
print("-" * 80)

# Check the data folder first, then the project folder
possible_paths = [
    BASE_DIR / "data" / "Telco-Customer-Churn.csv",
    BASE_DIR / "Telco-Customer-Churn.csv"
]

dataset_path = None

for path in possible_paths:
    if path.exists():
        dataset_path = path
        break

if dataset_path is None:
    raise FileNotFoundError(
        "Telco-Customer-Churn.csv was not found. "
        "Place it inside the data folder next to this Python file."
    )

df = pd.read_csv(dataset_path)

print(f"Dataset loaded successfully: {df.shape[0]} rows, {df.shape[1]} columns")
print(f"Dataset location: {dataset_path}")


# ============================================================================
# 2. INITIAL EXPLORATION
# ============================================================================

print("\n2. Initial Data Exploration")
print("-" * 80)

print(f"\nColumns:\n{list(df.columns)}")
print(f"\nData Types:\n{df.dtypes}")
print(f"\nFirst 5 Customers:\n{df.head()}")
print(f"\nBasic Statistics:\n{df.describe(include='all')}")


# ============================================================================
# 3. DATA CLEANING AND MISSING VALUES
# ============================================================================

print("\n3. Data Cleaning and Missing Values")
print("-" * 80)

# Remove extra spaces from column names
df.columns = df.columns.str.strip()

# Convert TotalCharges to numeric.
# Some rows contain blank spaces instead of numbers.
df['TotalCharges'] = pd.to_numeric(
    df['TotalCharges'].astype(str).str.strip(),
    errors='coerce'
)

print("Missing values before preprocessing:")
missing = df.isnull().sum()
missing_pct = (missing / len(df)) * 100

missing_df = pd.DataFrame({
    'Column': missing.index,
    'Missing_Count': missing.values,
    'Missing_Percentage': missing_pct.values
})

print(missing_df[missing_df['Missing_Count'] > 0])
print(f"\nTotal missing values: {df.isnull().sum().sum()}")


# ============================================================================
# 4. TARGET VARIABLE ANALYSIS (CHURN)
# ============================================================================

print("\n4. Target Variable Analysis - Churn")
print("-" * 80)

if 'Churn' not in df.columns:
    raise ValueError("The dataset does not contain a 'Churn' column.")

# Remove rows where the target is missing
df = df.dropna(subset=['Churn']).copy()

# Convert target into binary values:
# No = 0 (Customer Stayed)
# Yes = 1 (Customer Left)
df['Churn_Encoded'] = (
    df['Churn'].astype(str).str.strip().str.lower()
    .map({'no': 0, 'yes': 1})
)

if df['Churn_Encoded'].isnull().any():
    raise ValueError(
        "Unexpected values found in the Churn column. "
        "Expected only Yes and No."
    )

df['Churn_Encoded'] = df['Churn_Encoded'].astype(int)

print("\nCustomer Churn Distribution:")
print(df['Churn'].value_counts())

print("\nCustomer Churn Percentages:")
print(df['Churn'].value_counts(normalize=True) * 100)

print("\nBinary Classification Target:")
print(
    f"Stayed (0): {(df['Churn_Encoded'] == 0).sum()} customers "
    f"({(df['Churn_Encoded'] == 0).mean() * 100:.2f}%)"
)
print(
    f"Left (1): {(df['Churn_Encoded'] == 1).sum()} customers "
    f"({(df['Churn_Encoded'] == 1).mean() * 100:.2f}%)"
)


# ============================================================================
# 5. FEATURE SELECTION
# ============================================================================

print("\n5. Feature Selection")
print("-" * 80)

# customerID is only an identifier, so it is not used for prediction.
# Churn and Churn_Encoded are target columns, not input features.

excluded_columns = ['customerID', 'Churn', 'Churn_Encoded']

feature_columns = [
    column for column in df.columns
    if column not in excluded_columns
]

X = df[feature_columns].copy()
y = df['Churn_Encoded'].copy()

print(f"Selected features: {len(feature_columns)}")
print(f"Excluded columns: {excluded_columns}")
print(f"\nFeature names:\n{feature_columns}")


# ============================================================================
# 6. TRAINING AND TESTING SPLIT
# ============================================================================

print("\n6. Splitting Data into Training and Testing Sets")
print("-" * 80)

# 80% training data and 20% testing data.
# Stratification keeps the same churn proportions in both sets.

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print(f"Training samples: {X_train.shape[0]}")
print(f"Testing samples: {X_test.shape[0]}")
print(f"Training churn rate: {y_train.mean() * 100:.2f}%")
print(f"Testing churn rate: {y_test.mean() * 100:.2f}%")


# ============================================================================
# 7. CATEGORICAL ENCODING AND FEATURE SCALING
# ============================================================================

print("\n7. Encoding Categorical Variables and Scaling Features")
print("-" * 80)

# Identify numerical and categorical columns
numeric_features = X_train.select_dtypes(
    include=['int64', 'float64', 'int32', 'float32']
).columns.tolist()

categorical_features = X_train.select_dtypes(
    include=['object', 'category', 'bool']
).columns.tolist()

print(f"Numerical features: {len(numeric_features)}")
print(f"Categorical features: {len(categorical_features)}")

# Numerical columns:
# Fill missing values using the median, then standardize the values.
numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

# Categorical columns:
# Fill missing values using the most common value, then one-hot encode.
categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(
        handle_unknown='ignore',
        sparse_output=False
    ))
])

# Combine both preprocessing methods
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ],
    remainder='drop'
)

# Learn preprocessing information from training data only.
X_train_processed = preprocessor.fit_transform(X_train)

# Apply the same preprocessing to testing data.
X_test_processed = preprocessor.transform(X_test)

# Get the names of the processed features
feature_names = preprocessor.get_feature_names_out().tolist()

print("\nPreprocessing completed successfully.")
print(f"Processed training shape: {X_train_processed.shape}")
print(f"Processed testing shape: {X_test_processed.shape}")
print(f"Total processed features: {len(feature_names)}")


# ============================================================================
# 8. CORRELATION ANALYSIS
# ============================================================================

print("\n8. Correlation Analysis with Churn")
print("-" * 80)

# Create a numeric copy for correlation analysis
correlation_data = df.copy()

# Convert the target into a numeric column for correlation
correlation_data['Churn_Encoded'] = df['Churn_Encoded']

# Select numerical columns only
numeric_correlation = correlation_data.select_dtypes(
    include=['number']
)

correlation_with_target = (
    numeric_correlation.corr()['Churn_Encoded']
    .drop('Churn_Encoded')
    .sort_values(ascending=False)
)

print("\nCorrelation of Numerical Features with Churn:")
print(correlation_with_target)


# ============================================================================
# 9. SAVE PROCESSED DATA
# ============================================================================

print("\n9. Saving Processed Data")
print("-" * 80)

# Keep the original output filename so the next project stage
# can continue loading processed_data.pkl.

processed_data = {
    'X_train': X_train_processed,
    'X_test': X_test_processed,
    'y_train': y_train,
    'y_test': y_test,
    'feature_names': feature_names,
    'scaler': preprocessor,
    'preprocessor': preprocessor,
    'numeric_features': numeric_features,
    'categorical_features': categorical_features,
    'original_feature_names': feature_columns,
    'X_train_raw': X_train,
    'X_test_raw': X_test,
    'full_data': df
}

output_path = BASE_DIR / 'processed_data.pkl'

with open(output_path, 'wb') as file:
    pickle.dump(processed_data, file)

print(f"Processed data saved to: {output_path}")
print(f"Training samples: {X_train_processed.shape[0]}")
print(f"Testing samples: {X_test_processed.shape[0]}")
print(f"Processed features: {len(feature_names)}")


# ============================================================================
# 10. VISUALIZATION
# ============================================================================

print("\n10. Creating Customer Churn Visualizations")
print("-" * 80)

fig, axes = plt.subplots(2, 3, figsize=(18, 11))

# Plot 1: Customer churn distribution
df['Churn'].value_counts().reindex(['No', 'Yes']).plot(
    kind='bar',
    ax=axes[0, 0],
    color=['green', 'red']
)

axes[0, 0].set_title('Customer Churn Distribution')
axes[0, 0].set_xlabel('Churn Status')
axes[0, 0].set_ylabel('Number of Customers')
axes[0, 0].tick_params(axis='x', rotation=0)

# Plot 2: Churn by contract type
churn_by_contract = pd.crosstab(
    df['Contract'],
    df['Churn'],
    normalize='index'
)

churn_by_contract = churn_by_contract.reindex(
    columns=['No', 'Yes'],
    fill_value=0
)

churn_by_contract.plot(
    kind='bar',
    stacked=True,
    ax=axes[0, 1],
    color=['green', 'red']
)

axes[0, 1].set_title('Churn Rate by Contract Type')
axes[0, 1].set_xlabel('Contract Type')
axes[0, 1].set_ylabel('Proportion of Customers')
axes[0, 1].legend(title='Churn')
axes[0, 1].tick_params(axis='x', rotation=15)

# Plot 3: Tenure by churn status
sns.boxplot(
    data=df,
    x='Churn',
    y='tenure',
    order=['No', 'Yes'],
    ax=axes[0, 2]
)

axes[0, 2].set_title('Customer Tenure by Churn Status')
axes[0, 2].set_xlabel('Churn Status')
axes[0, 2].set_ylabel('Tenure (Months)')

# Plot 4: Monthly charges by churn status
sns.boxplot(
    data=df,
    x='Churn',
    y='MonthlyCharges',
    order=['No', 'Yes'],
    ax=axes[1, 0]
)

axes[1, 0].set_title('Monthly Charges by Churn Status')
axes[1, 0].set_xlabel('Churn Status')
axes[1, 0].set_ylabel('Monthly Charges')

# Plot 5: Total charges by churn status
sns.boxplot(
    data=df,
    x='Churn',
    y='TotalCharges',
    order=['No', 'Yes'],
    ax=axes[1, 1]
)

axes[1, 1].set_title('Total Charges by Churn Status')
axes[1, 1].set_xlabel('Churn Status')
axes[1, 1].set_ylabel('Total Charges')

# Plot 6: Numerical features most correlated with churn
top_correlations = correlation_with_target.abs().sort_values(
    ascending=False
).head(10).index

correlation_with_target.loc[top_correlations].sort_values().plot(
    kind='barh',
    ax=axes[1, 2],
    color='coral'
)

axes[1, 2].set_title('Top 10 Numerical Feature Correlations with Churn')
axes[1, 2].set_xlabel('Correlation Coefficient')

plt.tight_layout()

visualization_path = BASE_DIR / '1_data_exploration.png'

plt.savefig(
    visualization_path,
    dpi=300,
    bbox_inches='tight'
)

plt.close()

print(f"Visualization saved to: {visualization_path}")


# ============================================================================
# 11. COMPLETION
# ============================================================================

print("\n" + "=" * 80)
print("CUSTOMER CHURN DATA PREPROCESSING COMPLETED SUCCESSFULLY!")
print("=" * 80)
