
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"

def load_model():
    model = joblib.load(MODELS_DIR / "final_model.joblib")

    with open(MODELS_DIR / "model_config.json", encoding="utf-8") as file:
        config = json.load(file)

    return model, config


def prepare_features(data, config):
    df = data.copy()

    bill_columns = [f"bill_amt{i}" for i in range(1, 7)]
    payment_columns = [f"pay_amt{i}" for i in range(1, 7)]
    repayment_columns = [f"pay_{i}" for i in range(1, 7)]

    required = ["limit_bal"] + repayment_columns + bill_columns + payment_columns

    df = df[required].apply(pd.to_numeric, errors="raise")

    if not np.isfinite(df.to_numpy()).all():
        raise ValueError("Inputs must contain finite numeric values.")

    if (df["limit_bal"] <= 0).any():
        raise ValueError("Credit limit must be positive.")

    if (df[payment_columns] < 0).any().any():
        raise ValueError("Payment amounts cannot be negative.")

    if not df[repayment_columns].isin(range(-2, 9)).all().all():
        raise ValueError("Repayment status must be an integer from -2 to 8.")

    df["avg_bill_amount"] = df[bill_columns].mean(axis=1)
    df["avg_payment_amount"] = df[payment_columns].mean(axis=1)

    df["credit_utilization"] = df["bill_amt1"] / df["limit_bal"]

    df["avg_credit_utilization"] = (
        df["avg_bill_amount"] / df["limit_bal"]
    )

    df["max_payment_delay"] = (
        df[repayment_columns].clip(lower=0).max(axis=1)
    )

    df["delayed_months"] = (
        df[repayment_columns] > 0
    ).sum(axis=1)

    df["bill_amount_change"] = df["bill_amt1"] - df["bill_amt6"]

    df["payment_amount_change"] = df["pay_amt1"] - df["pay_amt6"]

    return df[config["feature_names"]]


def predict_risk(data, model, config):
    features = prepare_features(data, config)

    probabilities = model.predict_proba(features)[:, 1]

    predictions = (
        probabilities >= config["threshold"]
    ).astype(int)

    return pd.DataFrame({
        "Default Probability": probabilities,
        "Predicted Default": predictions,
        "Recommendation": np.where(
            predictions == 1,
            "Manual Review Recommended",
            "Not Flagged for Review"
        )
    }, index=features.index)
