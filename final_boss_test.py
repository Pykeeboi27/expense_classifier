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


# 3. THE FINAL BOSS LEVEL
final_boss_level = [
    # MORNING RUSH
    ("Bili ng taho", "Food & Groceries"),
    ("Nag-Angkas kasi late na", "Transportation"),
    ("Coffee bean breakfast", "Food & Groceries"),

    # ADULTING HITS
    ("Bayad Meralco due date", "Utilities"),
    ("Sunlife insurance premium", "Debt Payments & Financial Obligations"),  # or Financial
    ("Nag-withdraw para sa rent", "Housing & Accommodation"),

    # LIFESTYLE & SOCIALS
    ("Samgyup with barkada", "Food & Groceries"),
    ("Spotify family plan share", "Entertainment & Lifestyle"),
    ("Mobile Legends diamonds", "Entertainment & Lifestyle"),

    # HOME & TRICKY ONES
    ("Pa-repair ng aircon", "Household & Personal Care"),
    ("Watsons medicine and shampoo", "Health & Medical"),  # Mixed bag, usually Health dominates
    ("Cat food ubos na", "Household & Personal Care"),

    # ONLINE SHOPPING CHAOS
    ("Lazada delivery fee", "Irregular or Miscellaneous Expenses"),
    ("ShopeePay bills payment", "Debt Payments & Financial Obligations"),
    ("Checkout ng damit sa Shein", "Irregular or Miscellaneous Expenses"),

    # THE ULTIMATE PINOY WILDCARD
    ("Abuloy", "Irregular or Miscellaneous Expenses")  # Donation
]

print("\n" + "=" * 60)
print("🇵🇭  THE FINAL BOSS: CHAOTIC PINOY DAY  🇵🇭")
print("=" * 60)

score = 0
total = 0

for text, expected in final_boss_level:
    clean_input = normalize_text(text)
    pred = model.predict([clean_input])[0]
    probs = model.predict_proba([clean_input])[0]
    conf = np.max(probs) * 100

    # Flexible Logic for ambiguous items
    is_correct = False
    if pred == expected:
        is_correct = True
    elif "Watsons" in text and pred in ["Health & Medical", "Household & Personal Care"]:
        is_correct = True
    elif "repair" in text and pred in ["Household & Personal Care", "Utilities"]:
        is_correct = True

    icon = "✅" if is_correct else "❌"

    # Formatting
    note = ""
    if conf < 60: note = " (⚠️ Low Conf)"
    if conf > 90: note = " (🔥)"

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