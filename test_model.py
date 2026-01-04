import pandas as pd
import numpy as np
import pickle
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import seaborn as sns
import matplotlib.pyplot as plt

# 1. LOAD THE MODEL
print("Loading model...")
try:
    with open("expense_model.pkl", "rb") as f:
        model = pickle.load(f)
except FileNotFoundError:
    print("Error: 'expense_model.pkl' not found.")
    exit()


# 2. DEFINE PREPROCESSING (Crucial: Mimic app behavior)
# We must apply the same cleaning here that we do in the app
def normalize_text(text):
    text = str(text).lower()
    text = text.replace("mcdo", "mcdonalds")
    text = text.replace("kfc", "kentucky fried chicken")
    text = text.replace("wifi", "internet")
    text = ''.join(c for c in text if c.isalnum() or c.isspace())
    return text


# 3. LOAD GROUND TRUTH DATA
# We use the CSV to calculate metrics, but we must acknowledge
# that the model has likely seen this data already (Training Accuracy).
try:
    df = pd.read_csv("enhanced_expenses.csv")  # Or enhanced_expenses.csv if you switched
    # Drop duplicates to prevent skewed results from repeated rows
    df = df.drop_duplicates(subset=['description'])
except FileNotFoundError:
    print("Error: Data file not found.")
    exit()

print(f"Testing on {len(df)} unique historical records...")

# Apply normalization
df['clean_text'] = df['description'].apply(normalize_text)

# 4. PREDICT ON DATASET
y_true = df['category']
y_pred = model.predict(df['clean_text'])

# 5. GENERATE METRICS
print("\n" + "=" * 50)
print("METRICS REPORT")
print("=" * 50)
print(f"Overall Accuracy: {accuracy_score(y_true, y_pred):.2%}")
print("-" * 50)
print("Classification Report:")
print(classification_report(y_true, y_pred))

# 6. STRESS TEST (Unseen, Tricky Data)
# These are examples that might confuse a simple model.
# Format: (Input Text, Expected Category)
stress_tests = [
    ("Starbux coffee", "Food & Groceries"),  # Typo
    ("Grab car to hospital", "Transportation"),  # Ambiguous: Transport vs Health
    ("Hospital parking fee", "Health & Medical"),  # Context specific
    ("ShopeePay cash in", "Debt Payments & Financial Obligations"),  # Brand specific
    ("New iphone 15 pro", "Irregular or Miscellaneous Expenses"),  # High value item
    ("Meralco bill overdue", "Utilities"),  # Brand specific
    ("Condo assoc dues", "Housing & Accommodation"),  # Abbreviation
    ("Cat food", "Household & Personal Care"),  # Often confused with human food
]

print("\n" + "=" * 50)
print("STRESS TEST (Tricky/Unseen Inputs)")
print("=" * 50)

passed = 0
for text, expected in stress_tests:
    # Clean input
    clean_input = normalize_text(text)

    # Predict
    pred_cat = model.predict([clean_input])[0]
    probs = model.predict_proba([clean_input])[0]
    conf = np.max(probs) * 100

    status = "✅ PASS" if pred_cat == expected else f"❌ FAIL (Exp: {expected})"
    print(f"Input: '{text}'")
    print(f"   -> Pred: {pred_cat} ({conf:.1f}%) | {status}")
    if pred_cat == expected:
        passed += 1
    print("-" * 30)

print(f"Stress Test Score: {passed}/{len(stress_tests)}")

# 7. IDENTIFY CONFUSIONS
# Find rows where the model failed
df['predicted'] = y_pred
mistakes = df[df['category'] != df['predicted']]

if not mistakes.empty:
    print("\n" + "=" * 50)
    print("TOP 5 ACTUAL MISTAKES IN DATASET")
    print("=" * 50)
    print(mistakes[['description', 'category', 'predicted']].head(5).to_string(index=False))
else:
    print("\nNo mistakes found in historical dataset (Likely overfitting).")