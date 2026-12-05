"""Quick script to find students predicted to fail"""
import pickle
import pandas as pd
from sklearn.model_selection import train_test_split

# Load the processed data and trained models
with open('processed_data.pkl', 'rb') as f:
    data = pickle.load(f)

with open('trained_models.pkl', 'rb') as f:
    model_data = pickle.load(f)

# Get the best model
best_model = model_data['best_model']
X_test = data['X_test']

# Make predictions
y_pred = best_model.predict(X_test)
y_pred_proba = best_model.predict_proba(X_test)[:, 1]

# Load original data
df = pd.read_csv('Students Performance Dataset.csv')

# Split to get test set (same way as in stage 1)
train_df, test_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df['Final_Result'])

# Add predictions
test_df = test_df.copy()
test_df['Predicted_Failure'] = y_pred
test_df['Failure_Probability'] = y_pred_proba

# Get students predicted to fail, sorted by probability
failing_students = test_df[test_df['Predicted_Failure'] == 1].sort_values('Failure_Probability', ascending=False)

print("=" * 80)
print("STUDENTS WITH HIGH FAILURE PROBABILITY")
print("=" * 80)
print(f"\nTotal students predicted to fail: {len(failing_students)}\n")

print("TOP 15 STUDENT IDs TO SEARCH (Sorted by Failure Risk):")
print("-" * 80)

top_15 = failing_students.head(15)
for idx, (_, row) in enumerate(top_15.iterrows(), 1):
    print(f"{idx:2d}. {row['StudentID']} - {row['Failure_Probability']*100:.1f}% failure risk - {row['Department']} - CGPA: {row['CGPA']:.2f}")

print("\n" + "=" * 80)
print("COPY THESE STUDENT IDs TO SEARCH:")
print("=" * 80)
student_ids = failing_students['StudentID'].head(15).tolist()
for sid in student_ids:
    print(sid)
