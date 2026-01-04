import pickle
import numpy as np
import warnings

warnings.filterwarnings('ignore')

# 1. LOAD MODEL
try:
    with open("expense_model.pkl", "rb") as f:
        model = pickle.load(f)
except FileNotFoundError:
    print("Error: Wala yung model file!")
    exit()


# 2. PREPROCESSING
def normalize_text(text):
    text = str(text).lower()
    text = text.replace("mcdo", "mcdonalds")
    text = text.replace("kfc", "kentucky fried chicken")
    text = text.replace("wifi", "internet")
    text = ''.join(c for c in text if c.isalnum() or c.isspace())
    return text


# 3. MODERN SCENARIOS

scenarios = {
    "📱 DIGITAL BANKING & FINTECH": [
        ("Maya savings transfer", "Debt Payments & Financial Obligations"),  # or Savings/Transfer
        ("GCash send money", "Debt Payments & Financial Obligations"),
        ("Seabank transfer fee", "Debt Payments & Financial Obligations"),  # or Misc/Fee
        ("LazPayLater bill", "Debt Payments & Financial Obligations"),
        ("SpayLater payment", "Debt Payments & Financial Obligations")
    ],

    "🛵 DELIVERY & RIDE-HAILING APPS": [
        ("Foodpanda delivery fee", "Food & Groceries"),
        ("Lalamove delivery", "Irregular or Miscellaneous Expenses"),
        # Usually for items, could be Transport if moving house
        ("GrabFood milk tea", "Food & Groceries"),
        ("Toktok delivery", "Irregular or Miscellaneous Expenses"),
        ("MoveIt booking", "Transportation")
    ],

    "🇰🇷 K-CULTURE & TRENDS": [
        ("K-pop merch album", "Entertainment & Lifestyle"),
        ("Samgyupsal group meal", "Food & Groceries"),
        ("Korean corn dog", "Food & Groceries"),
        ("Bingsu dessert", "Food & Groceries"),
        ("Kdrama subscription", "Entertainment & Lifestyle")  # e.g. Viu/Netflix
    ],

    "🏠 WORK FROM HOME (WFH) ESSENTIALS": [
        ("Ergonomic chair", "Irregular or Miscellaneous Expenses"),  # or Household? Usually one-off purchase
        ("Ring light for meeting", "Irregular or Miscellaneous Expenses"),
        ("Laptop stand", "Irregular or Miscellaneous Expenses"),
        ("Fiber internet bill", "Utilities"),
        ("GrabMart office supplies", "Irregular or Miscellaneous Expenses")  # or Education/Work
    ]
}

print("\n" + "=" * 60)
print("🇵🇭  MODERN PINOY LIFE STRESS TEST  🇵🇭")
print("=" * 60)

score = 0
total = 0

for name, items in scenarios.items():
    print(f"\n{name}")
    print("-" * 60)

    for text, expected in items:
        clean_input = normalize_text(text)
        pred = model.predict([clean_input])[0]
        probs = model.predict_proba([clean_input])[0]
        conf = np.max(probs) * 100

        is_correct = (pred == expected)
        icon = "✅" if is_correct else "❌"

        # Highlight low confidence
        note = ""
        if conf < 60: note = " (⚠️ Low Conf)"

        print(f"📝 '{text}'")
        print(f"   ↳ {icon} {pred} ({conf:.1f}%){note}")

        if not is_correct:
            print(f"      (Expected: {expected})")
        else:
            score += 1
        total += 1

print("\n" + "=" * 60)
print(f"FINAL SCORE: {score}/{total}")
print("=" * 60)