import pandas as pd
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer


def normalize_text(text):
    text = str(text).lower()
    # Expand common abbreviations and brands
    text = text.replace("mcdo", "mcdonalds")
    text = text.replace("kfc", "kentucky fried chicken")
    text = text.replace("wifi", "internet")
    # Remove punctuation
    text = ''.join(c for c in text if c.isalnum() or c.isspace())
    return text

data = pd.read_csv("expenses.csv")  # ensure CSV is in same folder

# Normalize text column
data["description"] = data["description"].apply(normalize_text)

X = data["description"]
y = data["category"]

model = Pipeline([
    # TF-IDF vectorizer with word and character n-grams
    ("tfidf", TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1,3),   # word 1-3 grams
        analyzer='word',
        min_df=1,
        max_df=0.9
    )),
    # Logistic Regression classifier
    ("clf", LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        C=3.0,           # increase C to reduce regularization
        solver="saga"
    ))
])

model.fit(X, y)
print("Model trained successfully!")

with open("expense_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("Model saved as 'expense_model.pkl'.")
