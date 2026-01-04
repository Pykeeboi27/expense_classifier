from flask import Flask, request, jsonify
import pickle
import numpy as np
import re

app = Flask(__name__)

# Load the optimized model
try:
    with open("expense_model.pkl", "rb") as f:
        model = pickle.load(f)
    print("Model loaded successfully.")
except FileNotFoundError:
    print("Error: Model not found. Make sure expense_model.pkl is in the same folder.")
    exit()


# The same normalization logic used in training
def normalize_text(text):
    text = str(text).lower()
    # Expand common abbreviations and brands
    text = text.replace("mcdo", "mcdonalds")
    text = text.replace("kfc", "kentucky fried chicken")
    text = text.replace("wifi", "internet")
    # Remove punctuation
    text = ''.join(c for c in text if c.isalnum() or c.isspace())
    return text


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.json
        raw_description = data.get("description", "")

        if not raw_description:
            return jsonify({"error": "No description provided"}), 400

        # 1. Clean the input
        clean_description = normalize_text(raw_description)

        # 2. Predict
        predicted_category = model.predict([clean_description])[0]

        # 3. Get Confidence
        probabilities = model.predict_proba([clean_description])[0]
        max_confidence = float(np.max(probabilities)) * 100

        # 4. Return Result
        response = {
            "category": predicted_category,
            "confidence": f"{max_confidence:.2f}%",
            "original_input": raw_description
        }

        # Optional: Flag low confidence for the user
        if max_confidence < 50:
            response["warning"] = "Low confidence. Please verify."

        return jsonify(response)

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(debug=True, port=5000)