
from pathlib import Path
import streamlit as st
import pandas as pd
import numpy as np
import shap

from src.prediction import load_model, prepare_features, predict_risk

st.set_page_config(
    page_title="CreditRisk AI",
    page_icon="💳",
    layout="wide"
)

st.markdown("""
<style>
.block-container {
    max-width: 1150px;
    padding-top: 2rem;
    padding-bottom: 2rem;
}
[data-testid="stSidebar"] {
    background-color: #142B45;
}
[data-testid="stSidebar"] * {
    color: #FFFFFF !important;
}
[data-testid="stMetric"] {
    background: white;
    padding: 22px;
    border-radius: 14px;
    border: 1px solid #E2E8F0;
    box-shadow: 0 3px 12px rgba(20,43,69,0.05);
}
div.stButton > button,
div.stFormSubmitButton > button {
    border-radius: 9px;
    font-weight: 600;
    min-height: 45px;
}
.hero {
    background: linear-gradient(120deg, #142B45, #115E59);
    color: white;
    padding: 48px 36px;
    border-radius: 20px;
    margin-bottom: 24px;
}
.hero h1 {
    color: white;
    font-size: 42px;
    margin-bottom: 10px;
}
.hero p {
    color: #D1FAE5;
    font-size: 17px;
}
.feature-card {
    background: white;
    border: 1px solid #E2E8F0;
    border-radius: 16px;
    padding: 26px;
    min-height: 190px;
    box-shadow: 0 4px 15px rgba(20,43,69,0.05);
}
.feature-card h3 {
    color: #0D9488;
}
.risk-card {
    background: white;
    border-radius: 16px;
    padding: 28px;
    margin: 15px 0;
    border: 1px solid #E2E8F0;
}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def initialize():
    model, config = load_model()
    return model, config, shap.TreeExplainer(model)

model, config, explainer = initialize()

st.sidebar.title("CreditRisk AI")
st.sidebar.caption("Intelligent risk assessment")
st.sidebar.divider()

page = st.sidebar.radio(
    "WORKSPACE",
    ["Home", "Risk Assessment", "Batch Assessment"]
)

st.sidebar.divider()
st.sidebar.caption("Credit Risk Decision Support")
st.sidebar.caption("Version 2.0 | Academic Prototype")

if page == "Home":

    st.markdown("""
    <div class="hero">
        <p>INTELLIGENT FINANCIAL DECISION SUPPORT</p>
        <h1>CreditRisk AI</h1>
        <p>Understand credit risk. Prioritize reviews.
        Make more informed decisions.</p>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("Your risk assessment workspace")

    a, b, c = st.columns(3)

    a.markdown("""
    <div class="feature-card">
        <h3>01 · Assess</h3>
        <p>Evaluate an individual customer's financial
        history and estimated default probability.</p>
    </div>
    """, unsafe_allow_html=True)

    b.markdown("""
    <div class="feature-card">
        <h3>02 · Understand</h3>
        <p>Identify the financial factors influencing
        each risk assessment.</p>
    </div>
    """, unsafe_allow_html=True)

    c.markdown("""
    <div class="feature-card">
        <h3>03 · Prioritize</h3>
        <p>Identify customers who may benefit from
        additional manual review.</p>
    </div>
    """, unsafe_allow_html=True)

    st.write("")
    st.subheader("Model performance at a glance")

    a, b, c = st.columns(3)

    a.metric("Defaults Identified", "73.17%")
    b.metric("Estimated Cost Reduction", "51.14%")
    c.metric("Evaluation Records", "6,079")

    st.caption(
        "Historical test results. Cost reduction is based "
        "on hypothetical misclassification costs."
    )

    st.info(
        "Select Risk Assessment from the sidebar to begin, "
        "or Batch Assessment to evaluate multiple customers."
    )

elif page == "Risk Assessment":

    st.title("Customer Risk Assessment")

    st.caption(
        "Enter the customer's financial information "
        "to estimate next-month default risk."
    )

    with st.form("assessment"):

        st.subheader("Credit Information")

        limit = st.number_input(
            "Available credit limit (NT$)",
            min_value=1,
            value=150000,
            step=10000
        )

        customer = {"limit_bal": limit}

        st.subheader("Financial History")

        st.caption(
            "Month 1 is the most recent month. "
            "Enter the previous six months of financial activity."
        )

        a, b, c, d = st.columns([1, 2, 2, 2])

        a.markdown("**Period**")
        b.markdown("**Repayment status**")
        c.markdown("**Bill amount (NT$)**")
        d.markdown("**Payment (NT$)**")

        def status_label(value):
            if value == -2:
                return "-2 · Source code"
            if value == -1:
                return "-1 · Paid duly"
            if value == 0:
                return "0 · Source code"
            return f"{value} month(s) delayed"

        for i in range(1, 7):

            a, b, c, d = st.columns([1, 2, 2, 2])

            a.write(f"Month {i}")

            customer[f"pay_{i}"] = b.selectbox(
                f"Status {i}",
                list(range(-2, 9)),
                index=2,
                format_func=status_label,
                key=f"status_{i}",
                label_visibility="collapsed"
            )

            customer[f"bill_amt{i}"] = c.number_input(
                f"Bill {i}",
                value=50000,
                step=1000,
                key=f"bill_{i}",
                label_visibility="collapsed"
            )

            customer[f"pay_amt{i}"] = d.number_input(
                f"Payment {i}",
                min_value=0,
                value=5000,
                step=1000,
                key=f"payment_{i}",
                label_visibility="collapsed"
            )

        st.caption(
            "Repayment codes -2 and 0 are retained from "
            "the original dataset without assigning undocumented meanings."
        )

        submitted = st.form_submit_button(
            "Assess Credit Risk",
            type="primary",
            use_container_width=True
        )

    if submitted:

        try:
            data = pd.DataFrame([customer])

            result = predict_risk(data, model, config)
            features = prepare_features(data, config)

            probability = float(
                result.iloc[0]["Default Probability"]
            )

            flagged = probability >= config["threshold"]

            color = "#D97706" if flagged else "#16A34A"

            recommendation = (
                "Manual Review Recommended"
                if flagged else
                "Not Flagged for Review"
            )

            st.divider()
            st.subheader("Assessment Result")

            st.markdown(f"""
            <div class="risk-card">
                <p style="color:#64748B">
                    ESTIMATED DEFAULT PROBABILITY
                </p>
                <h1 style="color:{color};font-size:52px">
                    {probability:.2%}
                </h1>
                <div style="background:#E2E8F0;
                    height:12px;border-radius:10px">
                    <div style="background:{color};
                        width:{probability*100}%;
                        height:12px;border-radius:10px">
                    </div>
                </div>
                <h3 style="color:{color};margin-top:20px">
                    {recommendation}
                </h3>
                <p>Review threshold:
                    {config["threshold"]:.0%}
                </p>
            </div>
            """, unsafe_allow_html=True)

            if flagged:
                st.warning(
                    "Consider reviewing the customer's "
                    "financial circumstances before taking action."
                )
            else:
                st.success(
                    "The estimated probability is below "
                    "the manual review threshold."
                )

            names = {
                "limit_bal": "Credit limit",
                "avg_bill_amount": "Average outstanding balance",
                "avg_payment_amount": "Average payment amount",
                "credit_utilization": "Recent credit utilization",
                "avg_credit_utilization": "Average credit utilization",
                "max_payment_delay": "Maximum repayment delay",
                "delayed_months": "Number of delayed months",
                "bill_amount_change": "Change in outstanding balance",
                "payment_amount_change": "Change in payment amount"
            }

            for i in range(1, 7):
                names[f"pay_{i}"] = f"Month {i} repayment status"
                names[f"bill_amt{i}"] = f"Month {i} outstanding balance"
                names[f"pay_amt{i}"] = f"Month {i} payment amount"

            explanation = explainer(features)

            contributions = pd.DataFrame({
                "Feature": features.columns,
                "Impact": explanation.values[0]
            })

            contributions["Importance"] = (
                contributions["Impact"].abs()
            )

            contributions = contributions.nlargest(
                5, "Importance"
            )

            st.subheader("What influenced this assessment?")

            for _, item in contributions.iterrows():

                feature = item["Feature"]
                label = names.get(feature, feature)
                impact = float(item["Impact"])
                value = float(features.iloc[0][feature])

                if "utilization" in feature:
                    formatted = f"{value:.1%}"
                elif feature.startswith("pay_") and feature in [
                    f"pay_{i}" for i in range(1, 7)
                ]:
                    formatted = status_label(int(value))
                elif feature in ["max_payment_delay", "delayed_months"]:
                    formatted = f"{value:.0f} months"
                else:
                    formatted = f"NT${value:,.0f}"

                direction = (
                    "Increases estimated risk" if impact > 0
                    else "Decreases estimated risk" if impact < 0
                    else "No material contribution"
                )

                with st.container(border=True):

                    a, b = st.columns([2, 1])

                    a.markdown(f"**{label}**")
                    a.caption(formatted)

                    if impact > 0:
                        b.markdown(f":orange[{direction}]")
                    elif impact < 0:
                        b.markdown(f":green[{direction}]")
                    else:
                        b.caption(direction)

            st.caption(
                "Explanations are based on individual SHAP "
                "contributions to the model's prediction. "
                "They do not establish cause and effect."
            )

        except Exception as error:
            st.error(f"Unable to complete assessment: {error}")

elif page == "Batch Assessment":

    st.title("Batch Risk Assessment")

    st.caption(
        "Evaluate multiple customer records and "
        "identify cases requiring manual review."
    )

    columns = (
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
        for column in columns
    }])

    st.subheader("1. Prepare your file")

    st.write(
        "Download the template and enter financial "
        "information for each customer."
    )

    st.download_button(
        "Download CSV Template",
        template.to_csv(index=False),
        "customer_template.csv",
        "text/csv"
    )

    st.subheader("2. Upload customer records")

    st.caption(
        "Use anonymized financial records only. "
        "Do not include names or account numbers."
    )

    uploaded = st.file_uploader(
        "Select CSV file",
        type=["csv"]
    )

    if uploaded is not None:

        try:
            data = pd.read_csv(uploaded)

            if data.empty:
                raise ValueError("The uploaded file is empty.")

            results = predict_risk(data, model, config)

            results.insert(
                0, "Record", np.arange(1, len(results) + 1)
            )

            results["Default Probability (%)"] = (
                results["Default Probability"] * 100
            ).round(2)

            flagged = int(results["Predicted Default"].sum())

            st.subheader("3. Portfolio Risk Summary")

            a, b, c = st.columns(3)

            a.metric("Total Records", len(results))
            b.metric("Manual Review", flagged)
            c.metric("Not Flagged", len(results) - flagged)

            st.progress(flagged / len(results))

            st.caption(
                f"{flagged / len(results):.1%} of records "
                "are flagged for manual review."
            )

            output = results[[
                "Record",
                "Default Probability (%)",
                "Recommendation"
            ]].sort_values(
                "Default Probability (%)",
                ascending=False
            )

            st.dataframe(
                output,
                hide_index=True,
                use_container_width=True,
                column_config={
                    "Default Probability (%)":
                        st.column_config.ProgressColumn(
                            "Default Probability",
                            min_value=0,
                            max_value=100,
                            format="%.2f%%"
                        )
                }
            )

            st.download_button(
                "Download Assessment Results",
                output.to_csv(index=False),
                "credit_risk_assessment.csv",
                "text/csv",
                type="primary"
            )

        except Exception as error:
            st.error(f"Unable to process file: {error}")

st.divider()

st.caption(
    "CreditRisk AI | Academic decision support prototype | "
    "Historical Taiwan credit card data, 2005 | "
    "Not intended for automated lending decisions."
)
