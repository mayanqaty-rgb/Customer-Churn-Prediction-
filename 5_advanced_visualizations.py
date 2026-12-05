
"""
Advanced Visualizations and Dashboard
Creates comprehensive visualizations for the Customer Churn Prediction System
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
from pathlib import Path
import warnings

warnings.filterwarnings('ignore')

BASE_DIR = Path(__file__).resolve().parent

sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (16, 10)

print("=" * 80)
print("CUSTOMER CHURN VISUALIZATIONS")
print("=" * 80)

# ============================================================================
# LOAD DATA
# ============================================================================

print("\nLoading customer data...")

data_path = BASE_DIR / 'processed_data.pkl'

if not data_path.exists():
    raise FileNotFoundError(
        "processed_data.pkl was not found. Run the first two project stages first."
    )

with open(data_path, 'rb') as file:
    data = pickle.load(file)

df = data['full_data'].copy()

required_columns = [
    'Churn', 'gender', 'Contract', 'tenure',
    'MonthlyCharges', 'TotalCharges', 'InternetService',
    'PaymentMethod', 'SeniorCitizen'
]

missing_columns = [col for col in required_columns if col not in df.columns]

if missing_columns:
    raise ValueError(f"Missing required columns: {missing_columns}")

df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')

df['Churn_Encoded'] = (
    df['Churn'].astype(str).str.strip().str.lower().map(
        {'no': 0, 'yes': 1}
    )
)

df = df.dropna(subset=['Churn_Encoded'])

print(f"Loaded {len(df)} customers")
print(f"Customers who stayed: {(df['Churn_Encoded'] == 0).sum()}")
print(f"Customers who churned: {(df['Churn_Encoded'] == 1).sum()}")

# ============================================================================
# FIGURE 1: CUSTOMER DATA OVERVIEW
# ============================================================================

print("\nCreating Figure 1: Customer Data Overview...")

fig1 = plt.figure(figsize=(20, 12))
gs = fig1.add_gridspec(3, 4, hspace=0.4, wspace=0.35)

# 1. Churn Distribution
ax = fig1.add_subplot(gs[0, 0])

churn_counts = df['Churn'].value_counts().reindex(
    ['No', 'Yes'], fill_value=0
)

ax.bar(churn_counts.index, churn_counts.values,
       color=['green', 'red'])
ax.set_title('Customer Churn Distribution', fontweight='bold')
ax.set_xlabel('Churn')
ax.set_ylabel('Number of Customers')

for i, value in enumerate(churn_counts.values):
    ax.text(i, value + 20, str(value), ha='center')

# 2. Gender Distribution
ax = fig1.add_subplot(gs[0, 1])

gender_counts = df['gender'].value_counts()
ax.pie(
    gender_counts.values,
    labels=gender_counts.index,
    autopct='%1.1f%%',
    startangle=90
)
ax.set_title('Customer Gender Distribution', fontweight='bold')

# 3. Contract Distribution
ax = fig1.add_subplot(gs[0, 2])

contract_counts = df['Contract'].value_counts()
ax.bar(contract_counts.index, contract_counts.values, color='steelblue')
ax.set_title('Customers by Contract Type', fontweight='bold')
ax.set_xlabel('Contract')
ax.set_ylabel('Number of Customers')
ax.tick_params(axis='x', rotation=20)

# 4. Tenure Distribution
ax = fig1.add_subplot(gs[0, 3])

ax.hist(df['tenure'], bins=20, color='skyblue', edgecolor='black')
ax.set_title('Customer Tenure Distribution', fontweight='bold')
ax.set_xlabel('Tenure (Months)')
ax.set_ylabel('Number of Customers')

# 5. Monthly Charges Distribution
ax = fig1.add_subplot(gs[1, 0])

ax.hist(df['MonthlyCharges'], bins=25, color='orange', edgecolor='black')
ax.axvline(
    df['MonthlyCharges'].mean(),
    color='red',
    linestyle='--',
    label=f"Mean: {df['MonthlyCharges'].mean():.2f}"
)
ax.set_title('Monthly Charges Distribution', fontweight='bold')
ax.set_xlabel('Monthly Charges')
ax.set_ylabel('Number of Customers')
ax.legend()

# 6. Total Charges Distribution
ax = fig1.add_subplot(gs[1, 1])

ax.hist(
    df['TotalCharges'].dropna(),
    bins=25,
    color='purple',
    alpha=0.7,
    edgecolor='black'
)
ax.set_title('Total Charges Distribution', fontweight='bold')
ax.set_xlabel('Total Charges')
ax.set_ylabel('Number of Customers')

# 7. Monthly Charges vs Tenure
ax = fig1.add_subplot(gs[1, 2])

scatter = ax.scatter(
    df['tenure'],
    df['MonthlyCharges'],
    c=df['Churn_Encoded'],
    cmap='RdYlGn_r',
    alpha=0.5,
    s=20
)
ax.set_title('Monthly Charges vs Tenure', fontweight='bold')
ax.set_xlabel('Tenure (Months)')
ax.set_ylabel('Monthly Charges')

plt.colorbar(scatter, ax=ax, label='Churn (1 = Yes, 0 = No)')

# 8. Internet Service Distribution
ax = fig1.add_subplot(gs[1, 3])

internet_counts = df['InternetService'].value_counts()
ax.bar(internet_counts.index, internet_counts.values, color='teal')
ax.set_title('Customers by Internet Service', fontweight='bold')
ax.set_xlabel('Internet Service')
ax.set_ylabel('Number of Customers')
ax.tick_params(axis='x', rotation=20)

# 9. Churn Rate by Contract
ax = fig1.add_subplot(gs[2, 0])

contract_churn = (
    df.groupby('Contract')['Churn_Encoded'].mean() * 100
).sort_values()

contract_churn.plot(kind='barh', ax=ax, color='coral')
ax.set_title('Churn Rate by Contract', fontweight='bold')
ax.set_xlabel('Churn Rate (%)')
ax.set_ylabel('Contract Type')

# 10. Monthly Charges by Churn
ax = fig1.add_subplot(gs[2, 1])

sns.boxplot(
    data=df,
    x='Churn',
    y='MonthlyCharges',
    order=['No', 'Yes'],
    ax=ax
)
ax.set_title('Monthly Charges by Churn Status', fontweight='bold')
ax.set_xlabel('Churn')
ax.set_ylabel('Monthly Charges')

# 11. Churn Rate by Payment Method
ax = fig1.add_subplot(gs[2, 2])

payment_churn = (
    df.groupby('PaymentMethod')['Churn_Encoded'].mean() * 100
).sort_values()

payment_churn.plot(kind='bar', ax=ax, color='slateblue')
ax.set_title('Churn Rate by Payment Method', fontweight='bold')
ax.set_xlabel('Payment Method')
ax.set_ylabel('Churn Rate (%)')
ax.tick_params(axis='x', rotation=35)

# 12. Churn Rate by Senior Citizen Status
ax = fig1.add_subplot(gs[2, 3])

senior_churn = (
    df.groupby('SeniorCitizen')['Churn_Encoded'].mean() * 100
).reindex([0, 1])

ax.bar(
    ['Not Senior', 'Senior'],
    senior_churn.values,
    color=['#66b3ff', '#ff9999']
)
ax.set_title('Churn Rate by Senior Citizen Status', fontweight='bold')
ax.set_ylabel('Churn Rate (%)')

fig1.suptitle(
    'Customer Churn: Comprehensive Data Overview',
    fontsize=17,
    fontweight='bold'
)

plt.savefig(
    BASE_DIR / 'visualization_1_data_overview.png',
    dpi=300,
    bbox_inches='tight'
)

# ============================================================================
# FIGURE 2: CORRELATION AND FEATURE ANALYSIS
# ============================================================================

print("\nCreating Figure 2: Correlation and Feature Analysis...")

fig2, axes = plt.subplots(2, 2, figsize=(17, 13))

numeric_cols = [
    'SeniorCitizen',
    'tenure',
    'MonthlyCharges',
    'TotalCharges',
    'Churn_Encoded'
]

corr_matrix = df[numeric_cols].corr()

sns.heatmap(
    corr_matrix,
    annot=True,
    fmt='.2f',
    cmap='coolwarm',
    center=0,
    ax=axes[0, 0]
)

axes[0, 0].set_title(
    'Numeric Feature Correlation Matrix',
    fontweight='bold'
)

corr_with_churn = (
    corr_matrix['Churn_Encoded']
    .drop('Churn_Encoded')
    .sort_values()
)

corr_colors = [
    'red' if value > 0 else 'green'
    for value in corr_with_churn.values
]

corr_with_churn.plot(
    kind='barh',
    ax=axes[0, 1],
    color=corr_colors
)

axes[0, 1].set_title(
    'Numeric Features Correlated with Churn',
    fontweight='bold'
)
axes[0, 1].set_xlabel('Correlation Coefficient')
axes[0, 1].axvline(0, color='black', linewidth=0.7)

tenure_comparison = (
    df.groupby('Churn')['tenure'].mean()
).reindex(['No', 'Yes'])

axes[1, 0].bar(
    tenure_comparison.index,
    tenure_comparison.values,
    color=['green', 'red']
)

axes[1, 0].set_title(
    'Average Tenure: Stayed vs Churned',
    fontweight='bold'
)
axes[1, 0].set_xlabel('Churn')
axes[1, 0].set_ylabel('Average Tenure (Months)')

sns.boxplot(
    data=df,
    x='Churn',
    y='TotalCharges',
    order=['No', 'Yes'],
    ax=axes[1, 1]
)

axes[1, 1].set_title(
    'Total Charges: Stayed vs Churned',
    fontweight='bold'
)
axes[1, 1].set_xlabel('Churn')
axes[1, 1].set_ylabel('Total Charges')

plt.tight_layout()

plt.savefig(
    BASE_DIR / 'visualization_2_correlation_analysis.png',
    dpi=300,
    bbox_inches='tight'
)

# ============================================================================
# FIGURE 3: CUSTOMER CHURN INSIGHTS
# ============================================================================

print("\nCreating Figure 3: Customer Churn Insights...")

fig3, axes = plt.subplots(2, 3, figsize=(19, 11))

# 1. Churn Rate by Contract
contract_rate = (
    df.groupby('Contract')['Churn_Encoded'].mean() * 100
).sort_values()

axes[0, 0].bar(
    contract_rate.index,
    contract_rate.values,
    color='darkorange'
)
axes[0, 0].set_title('Churn Rate by Contract', fontweight='bold')
axes[0, 0].set_xlabel('Contract Type')
axes[0, 0].set_ylabel('Churn Rate (%)')
axes[0, 0].tick_params(axis='x', rotation=20)

# 2. Churn Rate by Internet Service
internet_rate = (
    df.groupby('InternetService')['Churn_Encoded'].mean() * 100
).sort_values()

axes[0, 1].bar(
    internet_rate.index,
    internet_rate.values,
    color='steelblue'
)
axes[0, 1].set_title('Churn Rate by Internet Service', fontweight='bold')
axes[0, 1].set_xlabel('Internet Service')
axes[0, 1].set_ylabel('Churn Rate (%)')

# 3. Churn Rate by Payment Method
payment_rate = (
    df.groupby('PaymentMethod')['Churn_Encoded'].mean() * 100
).sort_values()

axes[0, 2].bar(
    payment_rate.index,
    payment_rate.values,
    color='mediumpurple'
)
axes[0, 2].set_title('Churn Rate by Payment Method', fontweight='bold')
axes[0, 2].set_xlabel('Payment Method')
axes[0, 2].set_ylabel('Churn Rate (%)')
axes[0, 2].tick_params(axis='x', rotation=35)

# 4. Churn Rate by Tenure Group
df['TenureGroup'] = pd.cut(
    df['tenure'],
    bins=[-1, 12, 24, 48, 72],
    labels=[
        '0-12 Months',
        '13-24 Months',
        '25-48 Months',
        '49-72 Months'
    ]
)

tenure_churn = (
    df.groupby('TenureGroup', observed=False)['Churn_Encoded'].mean() * 100
)

axes[1, 0].bar(
    tenure_churn.index.astype(str),
    tenure_churn.values,
    color='teal'
)
axes[1, 0].set_title('Churn Rate by Customer Tenure', fontweight='bold')
axes[1, 0].set_xlabel('Tenure Group')
axes[1, 0].set_ylabel('Churn Rate (%)')
axes[1, 0].tick_params(axis='x', rotation=20)

# 5. Monthly Charges by Churn Status
for status, color in [('No', 'green'), ('Yes', 'red')]:
    axes[1, 1].hist(
        df.loc[df['Churn'] == status, 'MonthlyCharges'],
        bins=20,
        alpha=0.5,
        label=status,
        color=color
    )

axes[1, 1].set_title(
    'Monthly Charges: Stayed vs Churned',
    fontweight='bold'
)
axes[1, 1].set_xlabel('Monthly Charges')
axes[1, 1].set_ylabel('Number of Customers')
axes[1, 1].legend(title='Churn')

# 6. Churn Rate Among Customers Without Additional Services
service_columns = [
    'OnlineSecurity',
    'OnlineBackup',
    'DeviceProtection',
    'TechSupport'
]

service_rates = {}

for service in service_columns:
    without_service = df[df[service] != 'Yes']

    if len(without_service) > 0:
        service_rates[service] = (
            without_service['Churn_Encoded'].mean() * 100
        )
    else:
        service_rates[service] = 0

axes[1, 2].bar(
    service_rates.keys(),
    service_rates.values(),
    color='coral'
)

axes[1, 2].set_title(
    'Churn Rate Among Customers Without Each Service',
    fontweight='bold'
)
axes[1, 2].set_xlabel('Additional Service')
axes[1, 2].set_ylabel('Churn Rate (%)')
axes[1, 2].tick_params(axis='x', rotation=35)

plt.tight_layout()

plt.savefig(
    BASE_DIR / 'visualization_3_predictive_insights.png',
    dpi=300,
    bbox_inches='tight'
)

# ============================================================================
# FINISH
# ============================================================================

plt.close('all')

print("\n" + "=" * 80)
print("CUSTOMER CHURN VISUALIZATIONS COMPLETED!")
print("=" * 80)

print("\nGenerated Files:")
print("1. visualization_1_data_overview.png")
print("2. visualization_2_correlation_analysis.png")
print("3. visualization_3_predictive_insights.png")

print("=" * 80)
