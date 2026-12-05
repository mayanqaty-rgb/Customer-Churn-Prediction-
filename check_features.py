"""
Check actual feature importance from trained model
"""
import pickle
import numpy as np

# Load trained models
with open('trained_models.pkl', 'rb') as f:
    data = pickle.load(f)

model = data['best_model']
model_name = data['best_model_name']
features = data['feature_names']

print(f"Model: {model_name}")
print("=" * 70)
print()

# Check if model has feature importances (tree-based) or coefficients (linear)
if hasattr(model, 'feature_importances_'):
    # Tree-based models
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    print("Feature Importance Rankings (Tree-based):")
    print("-" * 70)
    for i, idx in enumerate(indices[:15], 1):
        print(f"{i:2d}. {features[idx]:30s} {importances[idx]:.6f} ({importances[idx]*100:.2f}%)")
        
elif hasattr(model, 'coef_'):
    # Linear models (Logistic Regression)
    coef = np.abs(model.coef_[0])
    indices = np.argsort(coef)[::-1]
    
    # Normalize to percentages
    total = coef.sum()
    
    print("Feature Coefficient Rankings (Logistic Regression):")
    print("-" * 70)
    for i, idx in enumerate(indices[:15], 1):
        importance_pct = (coef[idx] / total) * 100
        print(f"{i:2d}. {features[idx]:30s} {coef[idx]:.6f} ({importance_pct:.2f}%)")
else:
    print("Model doesn't have feature importance or coefficients")

print()
print("=" * 70)
print(f"Total features: {len(features)}")
print(f"Feature names: {features}")
