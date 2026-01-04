import pandas as pd

# 1. Load Data
try:
    df = pd.read_csv("enhanced_expenses.csv")
    print(f"Loaded {len(df)} rows. Installing Niche Lifestyle Patch...")
except FileNotFoundError:
    print("Error: enhanced_expenses.csv not found.")
    exit()

# 2. Niche Vocabulary Fixes
niche_fixes = [
    # --- ALTA / UPPER CLASS (Fix "Dues" & "Premium" confusion) ---
    {"description": "Golf club shares", "category": "Entertainment & Lifestyle"},
    {"description": "Country club dues", "category": "Entertainment & Lifestyle"}, # Override Housing guess
    {"description": "GrabCar Premium", "category": "Transportation"}, # Override Entertainment guess
    {"description": "Omakase dinner", "category": "Food & Groceries"},
    {"description": "Wine tasting", "category": "Entertainment & Lifestyle"},
    {"description": "Yeezy shoes", "category": "Irregular or Miscellaneous Expenses"},

    # --- FUR PARENTS (Fix Vet = Human Health confusion) ---
    {"description": "Vet clinic fee", "category": "Household & Personal Care"},
    {"description": "Veterinary services", "category": "Household & Personal Care"},
    {"description": "Cat litter sand", "category": "Household & Personal Care"},
    {"description": "Pet grooming", "category": "Household & Personal Care"},
    {"description": "Dog treats", "category": "Household & Personal Care"},
    {"description": "Anti-rabies for dog", "category": "Household & Personal Care"},

    # --- GYM RAT (Fix Food vs Health/Ent) ---
    {"description": "Anytime Fitness membership", "category": "Entertainment & Lifestyle"},
    {"description": "Gym membership fee", "category": "Entertainment & Lifestyle"},
    {"description": "Whey protein", "category": "Health & Medical"},
    {"description": "Creatine powder", "category": "Health & Medical"},
    {"description": "Yoga mat", "category": "Irregular or Miscellaneous Expenses"},

    # --- PROBINSYANO (Fix Perya) ---
    {"description": "Perya games", "category": "Entertainment & Lifestyle"},
    {"description": "Kajot laro", "category": "Entertainment & Lifestyle"},
    {"description": "Carnival rides", "category": "Entertainment & Lifestyle"},
    {"description": "Palengke vegetables", "category": "Food & Groceries"}
]

# 3. Super Boost (50x)
boosted_data = niche_fixes * 50
df_boosted = pd.DataFrame(boosted_data)

# 4. Combine and Save
df_final = pd.concat([df, df_boosted], ignore_index=True)
df_final.to_csv("enhanced_expenses.csv", index=False)

print(f"Update Complete! Added {len(df_boosted)} niche rows.")
print("The model now knows the difference between 'Condo Dues' and 'Golf Dues'.")