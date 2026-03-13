# Loan Approval Prediction API & Dashboard

A **Machine Learning-powered Flask web application** that predicts whether a loan application will be **approved or rejected** based on applicant financial and demographic information.

The project provides:

* A **REST API** for loan approval predictions
* A **web interface** for submitting applicant details
* A **dashboard API** for displaying dataset statistics

This project demonstrates **end-to-end ML deployment**, including model training, serving predictions through an API, and presenting insights through a dashboard.

---

# Features

* Predict **loan approval or rejection**
* Return **probability of approval and rejection**
* RESTful **Flask API**
* Web interface for input submission
* Dashboard API for dataset statistics
* Machine Learning model loaded using **joblib**

---

# Tech Stack

**Backend**

* Python
* Flask

**Machine Learning**

* Scikit-learn
* Pandas
* Joblib

**Frontend**

* HTML
* JavaScript
* Flask Templates (Jinja2)

---

# Project Structure

```
loan-approval-calculator/
│
├── app.py                # Flask API and web server
├── train_model.py        # Script to train the ML model
├── model.joblib          # Saved trained model
├── dashboard_stats.json  # Dataset statistics for dashboard
│
├── templates/
│   └── index.html        # Main web interface
│
└── README.md
```

---

# Input Features

The prediction model uses the following applicant data:

| Feature         | Description              |
| --------------- | ------------------------ |
| Age             | Applicant age            |
| Income          | Annual income            |
| LoanAmount      | Requested loan amount    |
| CreditScore     | Credit score             |
| YearsExperience | Years of work experience |
| Gender          | Male / Female            |
| Education       | Education level          |
| City            | Applicant city           |
| EmploymentType  | Salaried / Self-employed |

---

# API Endpoints

## Predict Loan Approval

**Endpoint**

```
POST /api/predict
```

**Request Body (JSON)**

```json
{
  "age": 30,
  "income": 60000,
  "loan_amount": 20000,
  "credit_score": 720,
  "years_experience": 5,
  "gender": "Male",
  "education": "Bachelors",
  "city": "New York",
  "employment_type": "Salaried"
}
```

**Response**

```json
{
  "prediction": 1,
  "approved": true,
  "probability_approved": 0.82,
  "probability_rejected": 0.18
}
```

---

## Dashboard Statistics

**Endpoint**

```
GET /api/dashboard
```

Returns dataset statistics used for visualization in the dashboard.

---

# Installation

### 1. Clone the repository

```bash
git clone https://github.com/yourusername/loan-approval-calculator.git
cd loan-approval-calculator
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Train the model

```bash
python train_model.py
```

This generates:

```
model.joblib
dashboard_stats.json
```

### 4. Run the Flask server

```bash
python app.py
```

The application will start at:

```
http://localhost:5000
```

---

# Example Workflow

1. Start the Flask server
2. Open the web interface
3. Enter applicant financial information
4. Submit the form
5. The API returns a **loan approval prediction and probability**

---

# Future Improvements

* Add **data visualizations to dashboard**
* Improve **model accuracy**
* Add **Docker deployment**
* Deploy API to **cloud (AWS / Render / Railway)**
* Implement **authentication and logging**

---

# Learning Goals

This project demonstrates:

* Deploying **Machine Learning models with Flask**
* Building **REST APIs**
* Handling **JSON requests and responses**
* Using **joblib for model serialization**
* Integrating **ML predictions with a web interface**

---

# License

This project is licensed under the **MIT License**.

---

# Author
Richard shaw
Developed as part of a **Machine Learning + Backend API project** to demonstrate production-style ML deployment.

