# Pinoy Expense Tracker ML

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Framework-Flask-green)](https://flask.palletsprojects.com/)
[![AI Assisted](https://img.shields.io/badge/AI-Assisted%20Development-purple)](#ai-development-disclosure)

A machine learning-powered expense tracker tailored for the Filipino context. It intelligently categorizes expenses (even with slang like \"tusok-tusok\", \"angkas\", or \"abuloy\") using a Natural Language Processing (NLP) model.

## Features
- **Smart Categorization:** Automatically sorts expenses into categories like Food, Transport, Bills, etc.
- **Pinoy-Friendly:** Understands local terms (\"Siomai rice\", \"Jeep bayad\", \"Gcash send\").
- **Confidence Score:** Tells you how sure the model is about its guess.
- **API Ready:** Built with Flask for easy integration into apps.

## Tech Stack
- **Python** (Core logic)
- **Scikit-Learn** (Machine Learning: Logistic Regression + TF-IDF)
- **Pandas** (Data processing)
- **Flask** (API Endpoint)

## Quick Start

### 1. Install Dependencies
```bash
pip install pandas
```

### 2. Train the Model
This generates the \`expense_model.pkl\` file needed for predictions.
```bash
python train_model.py
```

### 3. Run the App
Start the Flask server.
```bash
python app.py
```
*Output: Running on http://127.0.0.1:5000*

### 4. Test the API
Open a **new** terminal window and run one of the following commands:

**Mac / Linux / Git Bash:**
```bash
curl -X POST http://127.0.0.1:5000/predict \\
     -H \"Content-Type: application/json\" \\
     -d '{\"description\": \"Jeep bayad pa-cubao\"}'
```

**Windows PowerShell:**
```powershell
Invoke-RestMethod -Uri \"http://127.0.0.1:5000/predict\" -Method Post -ContentType \"application/json\" -Body '{\"description\": \"Jeep bayad pa-cubao\"}'
```
### 5. Test with Postman (GUI)
If you prefer a visual interface:
1. Open **Postman** and create a new request.
2. Change the method from **GET** to **POST**.
3. Enter the URL: \`http://127.0.0.1:5000/predict`
4. Go to the **Body** tab -> Select **raw** -> Select **JSON** from the dropdown.
5. Paste the test JSON:
   ```json
   {
     "description": "Samgyupsal date with barkada"
   }
   ```
6. Click **Send**. You should see the categorized result in the response area.
## AI Development Disclosure
This project was developed with the assistance of Artificial Intelligence tools.
- **Code Generation:** AI was used to scaffold the Flask structure and optimize the machine learning pipeline.
- **Data Augmentation:** Synthetic data generation was employed to expand the dataset with localized slang and demographic-specific scenarios.
- **Testing:** AI agents simulated various Filipino user personas to stress-test the categorization logic.