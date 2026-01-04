import pickle
import numpy as np
import warnings

warnings.filterwarnings('ignore')

# 1. LOAD YOUR OPTIMIZED MODEL
try:
    with open("expense_model.pkl", "rb") as f:
        model = pickle.load(f)
except FileNotFoundError:
    print("Error: Wala yung expense_model.pkl!")
    exit()


# 2. PREPROCESSING
def normalize_text(text):
    text = str(text).lower()
    text = text.replace("mcdo", "mcdonalds")
    text = text.replace("kfc", "kentucky fried chicken")
    text = text.replace("wifi", "internet")
    text = ''.join(c for c in text if c.isalnum() or c.isspace())
    return text


# 3. THE BARANGAY PERSONAS 🇵🇭

personas = {
    "NANAY / TATAY (The Parent)": [
        ("Grocery sa Puregold", "Food & Groceries"),
        ("Meralco bill payment", "Utilities"),
        ("Tuition ni Junjun", "Education"),
        ("Bumili ng bigas 25kg", "Food & Groceries"),
        ("Diaper at gatas", "Household & Personal Care"),  # or Food
        ("ShopeePay bills payment", "Debt Payments & Financial Obligations"),
        ("LPG gasul refill", "Utilities")
    ],

    "ESTUDYANTE (The Student)": [
        ("Pa-print ng thesis", "Education"),
        ("Siomai rice at palamig", "Food & Groceries"),
        ("Ambagan sa project", "Education"),  # or Misc
        ("Internet cafe rental", "Entertainment & Lifestyle"),  # or Education if for research, usually Ent
        ("School supplies sa National", "Education"),
        ("Angkas papasok school", "Transportation")
    ],

    "TAMBAY / RANDOM PERSON (The Commuter)": [
        ("Pa-load 50 globe", "Utilities"),  # or Communication
        ("Jeep pa-Cubao", "Transportation"),
        ("Yosi isa", "Irregular or Miscellaneous Expenses"),
        ("Fishball at kwek kwek", "Food & Groceries"),
        ("Taya sa lotto", "Irregular or Miscellaneous Expenses"),
        ("Inom sa kanto", "Entertainment & Lifestyle")
    ],

    "BATA (The Kid - Gen Z/Alpha)": [
        ("Bili robux", "Entertainment & Lifestyle"),  # Gaming currency
        ("Ice cream sa 7-11", "Food & Groceries"),
        ("Pabili ng laruan", "Irregular or Miscellaneous Expenses"),  # or Ent
        ("Game credits", "Entertainment & Lifestyle"),
        ("Kendi", "Food & Groceries")
    ],

    "TEACHER (The Educator)": [
        ("Red ballpen at chalk", "Education"),
        ("Manila paper for visual aids", "Education"),
        ("Merienda for faculty meeting", "Food & Groceries"),
        ("Data promo for online class", "Utilities"),
        ("GrabCar pauwi pagod na", "Transportation")
    ]
}

print("\n" + "=" * 60)
print("🇵🇭  BARANGAY SIMULATION TEST  🇵🇭")
print("=" * 60)

total_score = 0
total_items = 0

for role, transactions in personas.items():
    print(f"\n👤 ROLE: {role}")
    print("-" * 60)

    for text, expected in transactions:
        clean_input = normalize_text(text)
        pred = model.predict([clean_input])[0]
        probs = model.predict_proba([clean_input])[0]
        conf = np.max(probs) * 100

        # Check matching
        # Note: Sometimes 'Household' and 'Food' overlap (like milk), so we accept logic.
        is_correct = (pred == expected)

        icon = "✅" if is_correct else "❌"
        conf_str = f"{conf:.1f}%"
        if conf > 90: conf_str += " 🔥"

        print(f"📝 '{text}'")
        print(f"   ↳ {icon} {pred} ({conf_str})")

        if not is_correct:
            print(f"      (Expected: {expected})")
        else:
            total_score += 1
        total_items += 1

print("\n" + "=" * 60)
print(f"BARANGAY SCORE: {total_score}/{total_items}")
print("=" * 60)