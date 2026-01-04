import pandas as pd
import numpy as np
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

# 1. Load Data
try:
    df = pd.read_csv("enhanced_expenses.csv")
    print(f"Loaded {len(df)} rows.")
except FileNotFoundError:
    print("Error: enhanced_expenses.csv not found.")
    exit()


# 2. Preprocessing
def normalize_text(text):
    text = str(text).lower()
    text = text.replace("mcdo", "mcdonalds")
    text = text.replace("kfc", "kentucky fried chicken")
    text = text.replace("wifi", "internet")
    text = ''.join(c for c in text if c.isalnum() or c.isspace())
    return text


df["clean_text"] = df["description"].apply(normalize_text)

# 3. SPLIT DATA (The Fix for "Overfitting")
# We hide 20% of the data to see if the model actually learns, or just memorizes.
X_train, X_test, y_train, y_test = train_test_split(
    df["clean_text"],
    df["category"],
    test_size=0.2,
    random_state=42,
    stratify=df["category"]  # Ensures we don't miss small categories like "Debt"
)

# 4. OPTIMIZED PIPELINE
model = Pipeline([
    ("tfidf", TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 3),
        stop_words="english",

        # OPTIMIZATION 1: Ignore rare words (noise/typos)
        # If a word appears only once in the whole file, it's likely noise. Ignore it.
        min_df=2,

        max_df=0.9,
        sublinear_tf=True
    )),
    ("clf", LogisticRegression(
        max_iter=2000,
        class_weight="balanced",

        # OPTIMIZATION 2: Regularization (Lower C)
        # C=50 was "Memorize everything" (Overfitting)
        # C=5 is "Learn patterns, ignore outliers" (Robust)
        # Note: Since we have 50x duplicates for our rules, C=5 is still strong enough for >90% confidence.
        C=5.0,

        solver='lbfgs'
    ))
])

# 5. Train on 80% (Training Set)
print(f"Training on {len(X_train)} rows...")
model.fit(X_train, y_train)

# 6. Evaluate on 20% (Hidden Test Set)
# This score is your "Real World" accuracy.
preds = model.predict(X_test)
accuracy = accuracy_score(y_test, preds)

print("\n" + "=" * 50)
print(f"REALISTIC ACCURACY SCORE: {accuracy:.2%}")
print("=" * 50)
print("Note: If this is slightly lower than 100%, that is GOOD. It means the model is honest.")

# 7. Final Training for Production
# Now that we've verified the settings, we retrain on 100% of the data for the final app.
print("\nRetraining on full dataset for production...")
model.fit(df["clean_text"], df["category"])

with open("expense_model.pkl", "wb") as f:
    pickle.dump(model, f)
print("Saved optimized model to 'expense_model.pkl'")