# Loan Approval Predictor

A Flask web app for predicting loan approval using a Random Forest model trained on credit risk data.

## Setup

1. **Install dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

2. **Train the model** (choose one):
   - **Option A:** Run the notebook `loan approved data random forest.ipynb` (including the last cell that saves the model)
   - **Option B:** Run `python train_model.py` (requires the dataset—either place `loan_risk_prediction_dataset.csv` in this folder or have kagglehub configured)

3. **Start the Flask app:**

   ```bash
   python app.py
   ```

4. Open **http://localhost:5000** in your browser.

## Features

- **Prediction form:** Enter applicant details (age, income, loan amount, credit score, etc.) and get an approval/rejection prediction with probability.
- **Dashboard:** View dataset overview—total applications, approved/rejected counts, approval rate, and breakdowns by city, education, and employment type.

## Project Structure

```
├── app.py              # Flask API
├── train_model.py      # Model training script
├── model.joblib        # Saved model (created after training)
├── dashboard_stats.json # Dashboard data (created after training)
├── templates/
│   └── index.html      # Prediction form + dashboard
├── static/css/
│   └── style.css       # Styling
└── requirements.txt
```
