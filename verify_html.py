
"""
Compare Customer Churn documentation with actual model results.
"""
import pandas as pd

df = pd.read_csv("model_comparison_results.csv")

print("=" * 70)
print("ACTUAL CUSTOMER CHURN MODEL PERFORMANCE")
print("=" * 70)
print(df.to_string(index=False))

print("\n" + "=" * 70)
print("FORMATTED RESULTS FOR DOCUMENTATION")
print("=" * 70)

for _, row in df.iterrows():
    print(
        f"{row['Model']:25s} "
        f"Accuracy: {row['Accuracy'] * 100:.2f}%  "
        f"Precision: {row['Precision']:.4f}  "
        f"Recall: {row['Recall']:.4f}  "
        f"F1: {row['F1-Score']:.4f}"
    )

print("\n" + "=" * 70)
print("CHECKING EXPECTED MODEL RESULTS")
print("=" * 70)

expected = {
    "Logistic Regression": {
        "Accuracy": 0.738112,
        "Precision": 0.504303,
        "Recall": 0.783422,
        "F1-Score": 0.613613,
    },
    "SVM": {
        "Accuracy": 0.743790,
        "Precision": 0.511504,
        "Recall": 0.772727,
        "F1-Score": 0.615548,
    },
}

issues = []

for model, metrics in expected.items():
    matching = df[df["Model"] == model]

    if matching.empty:
        issues.append(f"Missing model: {model}")
        continue

    row = matching.iloc[0]

    for metric, expected_value in metrics.items():
        actual_value = row[metric]

        if abs(actual_value - expected_value) > 0.001:
            issues.append(
                f"{model} {metric}: expected {expected_value:.6f}, "
                f"actual {actual_value:.6f}"
            )

if issues:
    print("\nDifferences found:")
    for issue in issues:
        print(" - " + issue)
else:
    print("\nBoth models match the recorded project results.")

print("\nNote: Small differences may occur if the models are retrained.")
