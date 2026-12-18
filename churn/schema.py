"""The columns the model expects, with allowed values and ranges.

Used by data validation before training and by the API's request model, so both
always agree on what a valid customer row looks like."""

TARGET = "Churn"
ID_COLUMN = "customerID"

YES_NO = ["No", "Yes"]
NO_INTERNET = ["No", "No internet service", "Yes"]

CATEGORICAL: dict[str, list[str]] = {
    "gender": ["Female", "Male"],
    "Partner": YES_NO,
    "Dependents": YES_NO,
    "PhoneService": YES_NO,
    "MultipleLines": ["No", "No phone service", "Yes"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "OnlineSecurity": NO_INTERNET,
    "OnlineBackup": NO_INTERNET,
    "DeviceProtection": NO_INTERNET,
    "TechSupport": NO_INTERNET,
    "StreamingTV": NO_INTERNET,
    "StreamingMovies": NO_INTERNET,
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": YES_NO,
    "PaymentMethod": [
        "Bank transfer (automatic)",
        "Credit card (automatic)",
        "Electronic check",
        "Mailed check",
    ],
}

# (min, max) allowed values
NUMERIC: dict[str, tuple[float, float]] = {
    "SeniorCitizen": (0, 1),
    "tenure": (0, 120),
    "MonthlyCharges": (0, 500),
    "TotalCharges": (0, 50_000),
}

FEATURES = list(CATEGORICAL) + list(NUMERIC)
