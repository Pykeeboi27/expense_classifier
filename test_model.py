import pickle

# Load the trained model
with open("expense_model.pkl", "rb") as f:
    model = pickle.load(f)

tests = [
    "Lunch at Jollibee",
    "Bought groceries at Puregold",
    "Coffee and pastries",
    "Paid monthly apartment rent",
    "Condo lease payment",
    "Bedspace rental for February",
    "Electricity bill payment",
    "Paid monthly WiFi subscription",
    "Gas tank refill",
    "Jeepney fare to school",
    "Grab ride home",
    "Bus fare",
    "Doctor consultation fee",
    "Bought vitamins from pharmacy",
    "Dental checkup payment",
    "Tuition fee payment",
    "Bought notebooks and pens",
    "Printed school requirements",
    "Bought soap and shampoo",
    "Dishwashing liquid purchase",
    "Toothpaste and toothbrush",
    "Credit card installment",
    "Loan repayment",
    "Monthly savings deposit",
    "Birthday gift purchase",
    "Clothes shopping",
    "Unexpected expense",
    "Movie ticket",
    "Netflix subscription",
    "Gym membership"
]

for desc in tests:
    probs = model.predict_proba([desc])[0]
    pred = model.classes_[probs.argmax()]
    confidence = probs.max() * 100
    print(f"Input: {desc}\nPredicted Category: {pred} ({confidence:.2f}%)\n")
