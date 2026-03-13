"""
Flask API for Loan Approval Prediction and Dashboard.
"""
import os
import json
import joblib
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

# Load model and stats at startup
MODEL_PATH = os.path.join(os.path.dirname(__file__), "model.joblib")
STATS_PATH = os.path.join(os.path.dirname(__file__), "dashboard_stats.json")

model = None
dashboard_stats = {}


def load_model():
    global model
    if os.path.exists(MODEL_PATH):
        model = joblib.load(MODEL_PATH)
        return True
    return False


def load_stats():
    global dashboard_stats
    if os.path.exists(STATS_PATH):
        with open(STATS_PATH, "r") as f:
            dashboard_stats = json.load(f)
        return True
    return False


@app.route("/")
def index():
    """Serve the main page with prediction form and dashboard."""
    return render_template("index.html")


@app.route("/api/predict", methods=["POST"])
def predict():
    """Predict loan approval for a single applicant."""
    if model is None:
        return jsonify({"error": "Model not loaded. Run train_model.py first."}), 503

    try:
        data = request.get_json()
        if not data:
            data = request.form

        # Build input in correct column order
        input_data = {
            "Age": int(data.get("age", 0)),
            "Income": float(data.get("income", 0)),
            "LoanAmount": float(data.get("loan_amount", 0)),
            "CreditScore": float(data.get("credit_score", 0)),
            "YearsExperience": int(data.get("years_experience", 0)),
            "Gender": data.get("gender", "Male"),
            "Education": data.get("education", "Bachelors"),
            "City": data.get("city", "New York"),
            "EmploymentType": data.get("employment_type", "Salaried"),
        }

        import pandas as pd
        df = pd.DataFrame([input_data])

        prediction = model.predict(df)[0]
        proba = model.predict_proba(df)[0]

        return jsonify({
            "prediction": int(prediction),
            "approved": bool(prediction == 1),
            "probability_approved": round(float(proba[1]), 4),
            "probability_rejected": round(float(proba[0]), 4),
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.route("/api/dashboard")
def api_dashboard():
    """Return dashboard statistics as JSON."""
    if not dashboard_stats:
        load_stats()
    if not dashboard_stats:
        return jsonify({"error": "Dashboard stats not found. Run train_model.py first."}), 503
    return jsonify(dashboard_stats)


if __name__ == "__main__":
    if load_model():
        print("Model loaded successfully.")
    else:
        print("WARNING: Model not found. Run train_model.py first.")

    if load_stats():
        print("Dashboard stats loaded.")
    else:
        print("WARNING: Dashboard stats not found. Run train_model.py first.")

    app.run(debug=True, port=5000)
