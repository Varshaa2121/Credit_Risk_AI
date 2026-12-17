
from pathlib import Path
import pandas as pd
import numpy as np
import joblib
from xgboost import XGBClassifier
from src.prediction import load_model, prepare_features

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "processed"


def train_model():
    original_model, config = load_model()

    X_train = pd.read_csv(
        DATA_DIR / "X_train.csv",
        index_col="row_index"
    )

    y_train = pd.read_csv(
        DATA_DIR / "y_train.csv",
        index_col="row_index"
    ).squeeze("columns")

    X_val = pd.read_csv(
        DATA_DIR / "X_val.csv",
        index_col="row_index"
    )

    assert X_train.index.equals(y_train.index)

    X_train = prepare_features(X_train, config)
    X_val = prepare_features(X_val, config)

    model = XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
        tree_method="hist"
    )

    model.fit(X_train, y_train)

    original_probabilities = original_model.predict_proba(X_val)[:, 1]
    reproduced_probabilities = model.predict_proba(X_val)[:, 1]

    difference = np.max(
        np.abs(original_probabilities - reproduced_probabilities)
    )

    assert np.allclose(
        original_probabilities,
        reproduced_probabilities,
        atol=1e-6
    ), "Reproduced predictions do not match."

    joblib.dump(
        model,
        PROJECT_ROOT / "models" / "reproduced_model.joblib"
    )

    print("Training records:", len(X_train))
    print("Validation records:", len(X_val))
    print("Predictive features:", X_train.shape[1])
    print("Maximum prediction difference:", difference)
    print("Model reproducibility verified.")
    print("Original final model preserved.")


if __name__ == "__main__":
    train_model()
