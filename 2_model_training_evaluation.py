
"""
Stage 2: Model Training and Evaluation
Customer Churn Prediction System
"""

import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

warnings.filterwarnings('ignore')
sns.set_style('whitegrid')

BASE_DIR = Path(__file__).resolve().parent

print("=" * 80)
print("STAGE 2: CUSTOMER CHURN MODEL TRAINING AND EVALUATION")
print("=" * 80)


# ============================================================================
# 1. LOAD PROCESSED DATA
# ============================================================================

print("\n1. Loading Processed Data...")
print("-" * 80)

with open(BASE_DIR / 'processed_data.pkl', 'rb') as f:
    data = pickle.load(f)

X_train = data['X_train']
X_test = data['X_test']
y_train = data['y_train']
y_test = data['y_test']
feature_names = data['feature_names']

print("Processed data loaded successfully.")
print(f"Training samples: {X_train.shape[0]}")
print(f"Testing samples: {X_test.shape[0]}")
print(f"Features: {X_train.shape[1]}")


# ============================================================================
# 2. DEFINE AND TRAIN MODELS
# ============================================================================

print("\n2. Training Machine Learning Models...")
print("-" * 80)

# Logistic Regression:
# A supervised classification algorithm that estimates the
# probability that a customer will leave.

# SVM:
# A supervised algorithm that finds a decision boundary
# separating customers who leave from customers who stay.

models = {
    'Logistic Regression': LogisticRegression(
        random_state=42,
        max_iter=2000,
        class_weight='balanced'
    ),

    'SVM': SVC(
        kernel='rbf',
        C=1.0,
        probability=True,
        random_state=42,
        class_weight='balanced'
    )
}

results = {}
trained_models = {}

for name, model in models.items():

    print(f"\nTraining {name}...")

    # Train the model
    model.fit(X_train, y_train)

    # Predict customer churn
    y_pred = model.predict(X_test)

    # Get probability that a customer will leave
    y_pred_proba = model.predict_proba(X_test)[:, 1]

    # Calculate evaluation metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    roc_auc = roc_auc_score(y_test, y_pred_proba)

    results[name] = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'roc_auc': roc_auc,
        'predictions': y_pred,
        'probabilities': y_pred_proba
    }

    trained_models[name] = model

    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-Score: {f1:.4f}")
    print(f"ROC-AUC: {roc_auc:.4f}")


# ============================================================================
# 3. MODEL COMPARISON
# ============================================================================

print("\n3. Model Comparison Summary")
print("-" * 80)

results_df = pd.DataFrame({
    'Model': list(results.keys()),
    'Accuracy': [results[m]['accuracy'] for m in results],
    'Precision': [results[m]['precision'] for m in results],
    'Recall': [results[m]['recall'] for m in results],
    'F1-Score': [results[m]['f1_score'] for m in results],
    'ROC-AUC': [results[m]['roc_auc'] for m in results]
})

# F1-score balances precision and recall.
# It is useful when the target classes are imbalanced.
results_df = results_df.sort_values(
    'F1-Score',
    ascending=False
)

print(results_df.to_string(index=False))

# Select the model with the highest F1-score
best_model_name = results_df.iloc[0]['Model']
best_model = trained_models[best_model_name]

print(f"\nBest Model: {best_model_name}")
print(f"Best F1-Score: {results_df.iloc[0]['F1-Score']:.4f}")


# ============================================================================
# 4. DETAILED EVALUATION
# ============================================================================

print(f"\n4. Detailed Evaluation of {best_model_name}")
print("-" * 80)

y_pred_best = results[best_model_name]['predictions']
y_pred_proba_best = results[best_model_name]['probabilities']

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred_best,
        target_names=['Stayed (0)', 'Churned (1)'],
        zero_division=0
    )
)

# Confusion matrix
cm = confusion_matrix(y_test, y_pred_best)

print("\nConfusion Matrix:")
print(cm)

print(f"True Negatives: {cm[0, 0]} - Correctly predicted customers who stayed")
print(f"False Positives: {cm[0, 1]} - Predicted churn, but customer stayed")
print(f"False Negatives: {cm[1, 0]} - Predicted stay, but customer churned")
print(f"True Positives: {cm[1, 1]} - Correctly predicted customers who churned")


# ============================================================================
# 5. SAVE BEST MODEL AND RESULTS
# ============================================================================

print("\n5. Saving Trained Models and Results")
print("-" * 80)

model_data = {
    'best_model': best_model,
    'best_model_name': best_model_name,
    'all_models': trained_models,
    'results': results,
    'feature_names': feature_names,
    'preprocessor': data['preprocessor'],
    'scaler': data['scaler'],
    'numeric_features': data['numeric_features'],
    'categorical_features': data['categorical_features'],
    'original_feature_names': data['original_feature_names']
}

with open(BASE_DIR / 'trained_models.pkl', 'wb') as f:
    pickle.dump(model_data, f)

print(f"Best model saved: {best_model_name}")
print("All trained models saved to trained_models.pkl")


# ============================================================================
# 6. VISUALIZATIONS
# ============================================================================

print("\n6. Creating Model Evaluation Visualizations")
print("-" * 80)

fig, axes = plt.subplots(2, 3, figsize=(18, 12))

# Plot 1: F1-score comparison
results_df.sort_values('F1-Score').plot(
    x='Model',
    y='F1-Score',
    kind='barh',
    ax=axes[0, 0],
    legend=False,
    color='steelblue'
)

axes[0, 0].set_title('Model Comparison - F1-Score')
axes[0, 0].set_xlabel('F1-Score')
axes[0, 0].set_xlim(0, 1)

# Plot 2: Comparison of all metrics
metrics_to_plot = results_df.set_index('Model')[
    ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']
]

metrics_to_plot.plot(
    kind='bar',
    ax=axes[0, 1]
)

axes[0, 1].set_title('Comparison of Evaluation Metrics')
axes[0, 1].set_ylabel('Score')
axes[0, 1].set_ylim(0, 1)
axes[0, 1].tick_params(axis='x', rotation=0)

# Plot 3: Confusion matrix
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    cbar=False,
    xticklabels=['Stayed', 'Churned'],
    yticklabels=['Stayed', 'Churned'],
    ax=axes[0, 2]
)

axes[0, 2].set_title(f'Confusion Matrix - {best_model_name}')
axes[0, 2].set_xlabel('Predicted')
axes[0, 2].set_ylabel('Actual')

# Plot 4: ROC curves
for name in results:

    fpr, tpr, _ = roc_curve(
        y_test,
        results[name]['probabilities']
    )

    plt.sca(axes[1, 0])

    axes[1, 0].plot(
        fpr,
        tpr,
        label=f"{name} (AUC={results[name]['roc_auc']:.3f})"
    )

axes[1, 0].plot(
    [0, 1],
    [0, 1],
    'k--',
    label='Random Prediction'
)

axes[1, 0].set_title('ROC Curve Comparison')
axes[1, 0].set_xlabel('False Positive Rate')
axes[1, 0].set_ylabel('True Positive Rate')
axes[1, 0].legend(fontsize=8)
axes[1, 0].grid(True, alpha=0.3)

# Plot 5: Prediction probability distribution
axes[1, 1].hist(
    y_pred_proba_best[y_test == 0],
    bins=30,
    alpha=0.5,
    label='Customers Who Stayed'
)

axes[1, 1].hist(
    y_pred_proba_best[y_test == 1],
    bins=30,
    alpha=0.5,
    label='Customers Who Churned'
)

axes[1, 1].set_title('Predicted Churn Probability Distribution')
axes[1, 1].set_xlabel('Probability of Churn')
axes[1, 1].set_ylabel('Number of Customers')
axes[1, 1].legend()

# Plot 6: Actual vs predicted churn counts
comparison_df = pd.DataFrame({
    'Actual': y_test.value_counts().sort_index(),
    'Predicted': pd.Series(y_pred_best).value_counts().sort_index()
})

comparison_df.index = ['Stayed', 'Churned']

comparison_df.plot(
    kind='bar',
    ax=axes[1, 2]
)

axes[1, 2].set_title('Actual vs Predicted Customer Status')
axes[1, 2].set_ylabel('Number of Customers')
axes[1, 2].tick_params(axis='x', rotation=0)
axes[1, 2].legend()

plt.tight_layout()

plt.savefig(
    BASE_DIR / '2_model_evaluation.png',
    dpi=300,
    bbox_inches='tight'
)

plt.close()

print("Visualization saved to 2_model_evaluation.png")


# ============================================================================
# 7. SAVE COMPARISON RESULTS
# ============================================================================

results_df.to_csv(
    BASE_DIR / 'model_comparison_results.csv',
    index=False
)

print("Comparison results saved to model_comparison_results.csv")


# ============================================================================
# 8. COMPLETION
# ============================================================================

print("\n" + "=" * 80)
print("CUSTOMER CHURN MODEL TRAINING AND EVALUATION COMPLETED!")
print("=" * 80)
