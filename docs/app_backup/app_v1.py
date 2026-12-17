
from pathlib import Path
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap
import json

from src.prediction import load_model, prepare_features, predict_risk

PROJECT_ROOT = Path(__file__).resolve().parent
REPORTS_DIR = PROJECT_ROOT / "reports"

st.set_page_config(
    page_title="CreditRisk AI",
    page_icon="💳",
    layout="wide"
)

@st.cache_resource
def initialize_model():
    model, config = load_model()
    explainer = shap.TreeExplainer(model)
    return model, config, explainer

model, config, explainer = initialize_model()

with open(REPORTS_DIR / "final_evaluation_summary.json") as file:
    evaluation = json.load(file)

st.sidebar.title("💳 CreditRisk AI")

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Customer Risk Prediction",
        "Batch Prediction",
        "Model Performance",
        "Explainability and Fairness"
    ]
)

st.sidebar.divider()
st.sidebar.write("Model: XGBoost")
st.sidebar.write(f"Decision threshold: {config['threshold']:.2f}")
st.sidebar.write("Version: 1.0")
st.sidebar.caption("Academic decision support prototype")

if page == "Overview":

    st.title("CreditRisk AI")

    st.subheader(
        "Cost-Sensitive and Explainable AI for Credit Card Default Risk Prediction"
    )

    st.write(
        "An end-to-end business decision support system "
        "for identifying customers who may require manual credit risk review."
    )

    a, b, c, d = st.columns(4)

    a.metric("Test ROC-AUC", f"{evaluation['test_metrics']['ROC-AUC']:.4f}")
    b.metric("Default Detection", f"{evaluation['test_metrics']['Recall']:.2%}")
    c.metric("Estimated Cost Reduction", f"{evaluation['estimated_cost_reduction_pct']:.2f}%")
    d.metric("Predictive Features", config["number_of_features"])

    st.divider()

    st.subheader("System Workflow")

    st.info(
        "Financial Inputs → Feature Engineering → XGBoost "
        "→ Risk Prediction → SHAP Explanation → Manual Review"
    )

    st.subheader("Business Objective")

    st.write(
        "Reduce missed defaults while balancing unnecessary "
        "manual reviews through cost-sensitive threshold optimization."
    )

    st.warning(
        "This prototype uses historical Taiwanese credit card data from 2005. "
        "Cost assumptions are hypothetical. It is not intended for automated "
        "lending decisions or real-world deployment without further validation."
    )

elif page == "Customer Risk Prediction":

    st.title("Individual Customer Risk Assessment")

    with st.form("customer_form"):

        limit_bal = st.number_input(
            "Credit Limit (NT$)",
            min_value=1,
            value=150000,
            step=10000
        )

        customer = {"limit_bal": limit_bal}

        st.subheader("Six-Month Financial History")

        st.caption(
            "Month 1 is the most recent month. "
            "Positive repayment codes represent months of delay. "
            "Codes -2 and 0 are retained as recorded in the source dataset."
        )

        for i in range(1, 7):

            st.markdown(f"**Month {i}**")

            a, b, c = st.columns(3)

            customer[f"pay_{i}"] = a.selectbox(
                "Repayment Status",
                options=list(range(-2, 9)),
                index=2,
                key=f"status_{i}"
            )

            customer[f"bill_amt{i}"] = b.number_input(
                "Bill Amount (NT$)",
                value=50000,
                step=1000,
                key=f"bill_{i}"
            )

            customer[f"pay_amt{i}"] = c.number_input(
                "Payment Amount (NT$)",
                min_value=0,
                value=5000,
                step=1000,
                key=f"payment_{i}"
            )

        submitted = st.form_submit_button(
            "Assess Default Risk",
            type="primary"
        )

    if submitted:

        try:
            input_data = pd.DataFrame([customer])

            result = predict_risk(input_data, model, config)

            probability = float(
                result.iloc[0]["Default Probability"]
            )

            st.divider()

            a, b = st.columns(2)

            a.metric("Estimated Default Probability", f"{probability:.2%}")
            b.metric("Review Threshold", f"{config['threshold']:.0%}")

            st.progress(probability)

            if probability >= config["threshold"]:
                st.warning("Manual Review Recommended")
            else:
                st.success("Not Flagged for Review")

            st.caption(
                "A review flag is not a lending approval or rejection."
            )

            features = prepare_features(input_data, config)
            explanation = explainer(features)

            st.subheader("Individual SHAP Explanation")

            shap.plots.waterfall(
                explanation[0],
                max_display=12,
                show=False
            )

            st.pyplot(plt.gcf(), clear_figure=True)
            plt.close("all")

            st.caption(
                "Red contributions increase model log-odds of default. "
                "Blue contributions decrease them. "
                "These are model explanations, not causal effects."
            )

            with st.expander("View Engineered Features"):
                st.dataframe(features.T)

        except Exception as error:
            st.error(str(error))

elif page == "Batch Prediction":

    st.title("Batch Customer Risk Assessment")

    st.write("Upload a CSV containing the 19 original financial features.")

    required_columns = (
        ["limit_bal"]
        + [f"pay_{i}" for i in range(1, 7)]
        + [f"bill_amt{i}" for i in range(1, 7)]
        + [f"pay_amt{i}" for i in range(1, 7)]
    )

    template = pd.DataFrame([{
        column: (
            150000 if column == "limit_bal"
            else 50000 if column.startswith("bill_amt")
            else 5000 if column.startswith("pay_amt")
            else 0
        )
        for column in required_columns
    }])

    st.download_button(
        "Download CSV Template",
        template.to_csv(index=False),
        "customer_template.csv",
        "text/csv"
    )

    uploaded_file = st.file_uploader(
        "Upload Customer Dataset",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:
            data = pd.read_csv(uploaded_file)

            if data.empty:
                raise ValueError("The uploaded dataset is empty.")

            results = predict_risk(data, model, config)

            a, b, c = st.columns(3)

            a.metric("Total Customers", len(results))
            b.metric("Customers Flagged", int(results["Predicted Default"].sum()))
            c.metric("Review Rate", f"{results['Predicted Default'].mean():.2%}")

            st.dataframe(results, use_container_width=True)

            st.download_button(
                "Download Prediction Results",
                results.to_csv(index=False),
                "credit_risk_predictions.csv",
                "text/csv"
            )

        except Exception as error:
            st.error(str(error))

elif page == "Model Performance":

    st.title("Model Performance Dashboard")

    metrics = evaluation["test_metrics"]

    a, b, c, d = st.columns(4)

    a.metric("Accuracy", f"{metrics['Accuracy']:.2%}")
    b.metric("Precision", f"{metrics['Precision']:.2%}")
    c.metric("Recall", f"{metrics['Recall']:.2%}")
    d.metric("F1 Score", f"{metrics['F1 Score']:.4f}")

    st.subheader("Estimated Business Impact")

    a, b, c = st.columns(3)

    a.metric("Baseline Cost", f"NT${evaluation['baseline_cost']:,}")
    b.metric("Model Cost", f"NT${evaluation['final_model_cost']:,}")
    c.metric("Estimated Reduction", f"NT${evaluation['estimated_cost_reduction']:,}")

    st.caption("Simulated misclassification costs, not actual financial savings.")

    st.metric(
        "Manual Review Rate",
        f"{evaluation['manual_review_rate_pct']:.2f}%"
    )

    a, b = st.columns(2)

    a.image(str(REPORTS_DIR / "final_test_confusion_matrix.png"))
    b.image(str(REPORTS_DIR / "final_test_roc_curve.png"))

    a, b = st.columns(2)

    a.image(str(REPORTS_DIR / "final_test_precision_recall_curve.png"))
    b.image(str(REPORTS_DIR / "final_test_calibration.png"))

    st.image(
        str(REPORTS_DIR / "final_test_threshold_comparison.png")
    )

    st.subheader("Robustness Evaluation")

    st.dataframe(
        pd.read_csv(REPORTS_DIR / "robustness_results.csv")
    )

    st.subheader("Prediction Latency")

    st.dataframe(
        pd.read_csv(REPORTS_DIR / "prediction_latency_results.csv")
    )

elif page == "Explainability and Fairness":

    st.title("Explainable and Responsible AI")

    st.subheader("Global SHAP Explanation")

    st.image(
        str(REPORTS_DIR / "shap_global_explanation.png")
    )

    st.dataframe(
        pd.read_csv(REPORTS_DIR / "shap_feature_importance.csv").head(10)
    )

    st.subheader("Individual Explanation Example")

    st.image(
        str(REPORTS_DIR / "shap_individual_explanation.png")
    )

    st.subheader("Demographic Fairness Assessment")

    st.dataframe(
        pd.read_csv(REPORTS_DIR / "demographic_fairness_results.csv")
    )

    st.subheader("Fairness Metric Gaps")

    st.dataframe(
        pd.read_csv(REPORTS_DIR / "demographic_fairness_gaps.csv")
    )

    st.warning(
        "Demographic attributes are excluded from model inputs, "
        "but disparities remain across groups. "
        "Small subgroup results should be interpreted cautiously. "
        "This assessment does not establish fairness or regulatory compliance."
    )

st.sidebar.divider()
st.sidebar.caption("CreditRisk AI | Business Project in Big Data & AI")
