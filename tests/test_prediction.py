
import numpy as np
import pandas as pd
import pytest

from src.prediction import load_model, prepare_features, predict_risk

model, config = load_model()

@pytest.fixture
def customer():
    data = {"limit_bal": 150000}

    for i in range(1, 7):
        data[f"pay_{i}"] = 0
        data[f"bill_amt{i}"] = 50000
        data[f"pay_amt{i}"] = 5000

    return pd.DataFrame([data])


def test_model_loading():
    assert model is not None


def test_decision_threshold():
    assert config["threshold"] == 0.18


def test_feature_count(customer):
    assert prepare_features(customer, config).shape == (1, 27)


def test_feature_order(customer):
    assert prepare_features(customer, config).columns.tolist() == config["feature_names"]


def test_credit_utilization(customer):
    features = prepare_features(customer, config)
    assert np.isclose(features.iloc[0]["credit_utilization"], 1/3)


def test_average_payment(customer):
    features = prepare_features(customer, config)
    assert features.iloc[0]["avg_payment_amount"] == 5000


def test_delayed_months(customer):
    customer["pay_1"] = 2
    customer["pay_2"] = 3
    features = prepare_features(customer, config)
    assert features.iloc[0]["delayed_months"] == 2
    assert features.iloc[0]["max_payment_delay"] == 3


def test_probability_range(customer):
    result = predict_risk(customer, model, config)
    assert result["Default Probability"].between(0, 1).all()


def test_prediction_consistency(customer):
    result = predict_risk(customer, model, config)
    expected = (result["Default Probability"] >= 0.18).astype(int)
    assert np.array_equal(result["Predicted Default"], expected)


def test_reference_prediction(customer):
    result = predict_risk(customer, model, config)
    assert np.isclose(result.iloc[0]["Default Probability"], 0.0404, atol=0.0001)


def test_batch_prediction(customer):
    batch = pd.concat([customer] * 10, ignore_index=True)
    result = predict_risk(batch, model, config)
    assert len(result) == 10
    assert result["Default Probability"].nunique() == 1


def test_invalid_credit_limit(customer):
    customer["limit_bal"] = 0
    with pytest.raises(ValueError):
        prepare_features(customer, config)


def test_invalid_repayment_status(customer):
    customer["pay_1"] = 10
    with pytest.raises(ValueError):
        prepare_features(customer, config)


def test_negative_payment(customer):
    customer["pay_amt1"] = -100
    with pytest.raises(ValueError):
        prepare_features(customer, config)


def test_missing_feature(customer):
    customer = customer.drop(columns=["bill_amt1"])
    with pytest.raises(KeyError):
        prepare_features(customer, config)


def test_missing_value(customer):
    customer["bill_amt1"] = np.nan
    with pytest.raises(ValueError):
        prepare_features(customer, config)


def test_infinite_value(customer):
    customer["bill_amt1"] = np.inf
    with pytest.raises(ValueError):
        prepare_features(customer, config)


def test_negative_bill_allowed(customer):
    customer["bill_amt1"] = -5000
    features = prepare_features(customer, config)
    assert features.iloc[0]["credit_utilization"] < 0
