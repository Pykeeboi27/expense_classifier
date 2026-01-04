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


# 3. SCENARIOS

scenarios = {
    "👩‍💻 THE FREELANCER (WFH / Digital Nomad)": [
        ("Upwork service fee", "Irregular or Miscellaneous Expenses"),  # or Debt/Business
        ("Coworking space daily rate", "Irregular or Miscellaneous Expenses"),  # or Rent? usually Misc for day pass
        ("Coffee shop wifi rental", "Food & Groceries"),  # or Entertainment/Misc
        ("Zoom pro subscription", "Education"),  # or Misc/Subscription
        ("New mechanical keyboard", "Irregular or Miscellaneous Expenses"),
        ("GCash cash in for client", "Debt Payments & Financial Obligations")
    ],

    "✈️ THE BAKASYONISTA (Traveler)": [
        ("Cebu Pacific promo fare", "Transportation"),
        ("Airbnb booking Tagaytay", "Housing & Accommodation"),  # or Travel/Ent
        ("Pasalubong - Buko Pie", "Food & Groceries"),
        ("Entrance fee sa Museum", "Entertainment & Lifestyle"),
        ("Grab to NAIA terminal 3", "Transportation"),
        ("Sunblock and toiletries", "Household & Personal Care")
    ],

    "💸 PETSA DE PELIGRO (Budget Survival Mode)": [
        ("Sardinas at itlog", "Food & Groceries"),
        ("Pancit canton lucky me", "Food & Groceries"),
        ("Sangla alahas", "Debt Payments & Financial Obligations"),
        # Or Income? Usually tracking expense of interest or the act
        ("Utang kay Aling Nena", "Debt Payments & Financial Obligations"),
        # Loan *payment* or getting loan? Usually tracking payment
        ("Bus na hindi aircon", "Transportation"),
        ("Half rice lang", "Food & Groceries")
    ],

    "hospital_emergency": [  # "🚑 MEDICAL EMERGENCY (Health Crisis)"
        ("Emergency room fee", "Health & Medical"),
        ("Blood test and X-ray", "Health & Medical"),
        ("Antibiotics mercury drug", "Health & Medical"),
        ("Grab pauwi galing ospital", "Transportation"),
        ("Fruits for patient", "Food & Groceries")
    ]
}

print("\n" + "=" * 60)
print("🇵🇭  SPECIAL SCENARIOS STRESS TEST  🇵🇭")
print("=" * 60)

score = 0
total = 0

for name, items in scenarios.items():
    if name == "hospital_emergency":
        print(f"\n🚑 MEDICAL EMERGENCY (Health Crisis)")
    else:
        print(f"\n{name}")
    print("-" * 60)

    for text, expected in items:
        clean_input = normalize_text(text)
        pred = model.predict([clean_input])[0]
        probs = model.predict_proba([clean_input])[0]
        conf = np.max(probs) * 100

        is_correct = (pred == expected)
        icon = "✅" if is_correct else "❌"

        # Highlight low confidence even if correct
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