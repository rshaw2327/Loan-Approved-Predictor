"""
Train the loan approval Random Forest model and save the pipeline.
Run this script before starting the Flask app.
"""
import os
import json
import pandas as pd
import joblib
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

# Column definitions (must match notebook)
ordinal_columns = ["Education"]
onehot_cols = ["Gender", "EmploymentType", "City"]
numeric_cols = ["Age", "CreditScore", "YearsExperience"]
standard_cols = ["Income", "LoanAmount"]


def load_data():
    """Load dataset - try kagglehub first, then local CSV."""
    csv_path = os.path.join(os.path.dirname(__file__), "loan_risk_prediction_dataset.csv")
    if os.path.exists(csv_path):
        return pd.read_csv(csv_path)
    try:
        import kagglehub
        path = kagglehub.dataset_download("algozee/credit-risk-and-loan-default-analysis-dataset")
        file_path = os.path.join(path, "loan_risk_prediction_dataset.csv")
        return pd.read_csv(file_path)
    except Exception as e:
        raise FileNotFoundError(
            f"Dataset not found. Either place 'loan_risk_prediction_dataset.csv' in this folder "
            f"or ensure kagglehub is configured. Error: {e}"
        )


def preprocess(df):
    """Apply same preprocessing as notebook."""
    df = df.copy()
    if "CreditScore " in df.columns:
        df = df.drop(columns=["CreditScore "])
    df["Income"] = df["Income"].fillna(df["Income"].mean().round(0))
    df["CreditScore"] = df["CreditScore"].fillna(df["CreditScore"].mean().round(0))
    df = df.dropna(subset=["Education"])
    return df


def build_pipeline():
    """Build the same pipeline as the notebook."""
    standard_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("standardscaler", StandardScaler())
    ])
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ])
    ordinal_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ordinal_encoder", OrdinalEncoder(
            categories=[["High School", "Bachelors", "Masters", "PhD"]]
        )),
    ])
    ohe_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore"))
    ])
    preprocessor = ColumnTransformer([
        ("standard_pipeline", standard_pipeline, standard_cols),
        ("numeric_pipeline", numeric_pipeline, numeric_cols),
        ("ordinal_pipeline", ordinal_pipeline, ordinal_columns),
        ("ohe_hot_encoder_pipeline", ohe_pipeline, onehot_cols)
    ])
    return Pipeline([
        ("preprocessing", preprocessor),
        ("model", RandomForestClassifier(random_state=42))
    ])


def compute_dashboard_stats(df):
    """Compute dashboard statistics from the dataset."""
    total = len(df)
    approved = df["LoanApproved"].sum()
    rejected = total - approved
    approval_rate = round(100 * approved / total, 1) if total > 0 else 0

    by_city = df.groupby("City")["LoanApproved"].agg(["sum", "count"]).reset_index()
    by_city["approval_rate"] = (100 * by_city["sum"] / by_city["count"]).round(1)
    by_city = by_city.rename(columns={"sum": "approved", "count": "total"})
    city_stats = by_city.to_dict(orient="records")

    by_education = df.groupby("Education")["LoanApproved"].agg(["sum", "count"]).reset_index()
    by_education["approval_rate"] = (100 * by_education["sum"] / by_education["count"]).round(1)
    by_education = by_education.rename(columns={"sum": "approved", "count": "total"})
    education_stats = by_education.to_dict(orient="records")

    by_employment = df.groupby("EmploymentType")["LoanApproved"].agg(["sum", "count"]).reset_index()
    by_employment["approval_rate"] = (100 * by_employment["sum"] / by_employment["count"]).round(1)
    by_employment = by_employment.rename(columns={"sum": "approved", "count": "total"})
    employment_stats = by_employment.to_dict(orient="records")

    return {
        "total": int(total),
        "approved": int(approved),
        "rejected": int(rejected),
        "approval_rate": approval_rate,
        "by_city": city_stats,
        "by_education": education_stats,
        "by_employment": employment_stats,
    }


def main():
    print("Loading data...")
    df = load_data()
    df = preprocess(df)

    X = df.drop(columns="LoanApproved")
    y = df["LoanApproved"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, train_size=0.8, random_state=42
    )

    print("Training model...")
    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    score = pipeline.score(X_test, y_test)
    print(f"Test accuracy: {score:.4f}")

    base_dir = os.path.dirname(__file__)
    model_path = os.path.join(base_dir, "model.joblib")
    joblib.dump(pipeline, model_path)
    print(f"Model saved to {model_path}")

    # Save dashboard stats
    stats = compute_dashboard_stats(df)
    stats_path = os.path.join(base_dir, "dashboard_stats.json")
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)
    print(f"Dashboard stats saved to {stats_path}")


if __name__ == "__main__":
    main()
