from flask import Flask, request, jsonify
import pickle
import numpy as np

app = Flask(__name__)

with open("expense_model.pkl", "rb") as f:
    model = pickle.load(f)

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json
    description = data.get("description", "")

    # Predict category
    predicted_category = model.predict([description])[0]

    # Get confidence scores
    probabilities = model.predict_proba([description])[0]
    max_confidence = float(np.max(probabilities))

    return jsonify({
        "category": predicted_category,
        "confidence": round(max_confidence * 100, 2)
    })

if __name__ == "__main__":
    app.run(debug=True)
