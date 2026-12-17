# CreditRisk AI

## Project Title

Cost-Sensitive and Explainable AI for Credit Card Default Risk Prediction: An End-to-End Business Decision Support System

## Project Overview

CreditRisk AI is a machine learning decision support system designed to help credit risk managers identify customers requiring manual review based on their predicted probability of credit card default.

The system combines predictive modelling, cost-sensitive decision-making, explainable AI, fairness evaluation and an interactive Streamlit application.

## Business Objectives

- Identify customers at risk of default.
- Reduce estimated misclassification costs.
- Provide transparent individual risk explanations.
- Support human-led credit risk assessment.

## Dataset

UCI Default of Credit Card Clients Dataset

- Records: 30,000
- Original predictors: 23
- Final predictive features: 27
- Default rate: 22.12%
- Source: Taiwan, 2005
- License: CC BY 4.0

Dataset URL:
https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients

DOI: https://doi.org/10.24432/C55S3H

## System Architecture

```mermaid
flowchart TD
    A[Raw Dataset] --> B[Data Understanding and Cleaning]
    B --> C[Feature Engineering]
    C --> D[Group-Aware Data Splitting]
    D --> E[Baseline and Advanced Models]
    E --> F[Validation-Based Cost Optimization]
    F --> G[Final XGBoost Model]
    G --> H[Held-Out Test Evaluation]
    H --> I[Explainability and Fairness]
    G --> J[Prediction Module]
    J --> K[Streamlit Application]
    K --> L[Human Review Decision Support]
```

## Technologies

Python, Pandas, NumPy, Scikit-learn, XGBoost, SHAP, Streamlit, MLflow, Pytest, Jupyter Notebook and Git.

## Final Model Performance

| Metric | Held-Out Test Result |
|---|---:|
| Model | XGBoost |
| Decision threshold | 0.18 |
| Test records | 6,079 |
| Accuracy | 69.27% |
| Precision | 39.92% |
| Recall | 73.17% |
| F1-score | 51.66% |
| ROC-AUC | 0.7821 |
| Average precision | 0.5464 |
| Estimated cost reduction | 51.14% |
| Manual review rate | 41.13% |

Cost estimates assume NT$1,000 per false positive and NT$5,000 per false negative. These are hypothetical misclassification costs, not observed financial savings.

## Project Structure

- data/raw: Original dataset
- data/processed: Prepared datasets
- 01 to 09 .ipynb files: Research and development notebooks in the project root
- src: Reusable prediction and training modules
- models: Trained models and configuration
- tests: Automated tests
- reports: Evaluation results and visualizations
- docs: Supporting documentation
- app.py: Streamlit application
- requirements.txt: Pinned project dependencies

## Installation

Python version: 3.12.4

Create a virtual environment:

    python -m venv .venv

Activate the virtual environment on Windows:

    .venv/Scripts/activate

Install dependencies:

    python -m pip install -r requirements.txt

The dependencies were verified in the development environment. A fresh environment installation has not yet been independently verified.

## Run the Application

From the project root:

    python -m streamlit run app.py

The application supports individual risk assessment, SHAP-based explanations, batch CSV assessment and downloadable results.

## Reproduce the Analysis

Download the original dataset from UCI and place the Excel file in data/raw with the filename default of credit card clients.xls.

Run the analysis notebooks 01 through 07 in numerical order.

The notebooks currently expect the credit-risk-ai project folder under the user's Documents directory.

After generating the processed datasets, reproduce the final model:

    python -m src.train

## Automated Testing

    python -m pytest tests -v

All 18 implemented tests passed. The reproduced model achieved zero prediction difference on the validation dataset.

## Experiment Tracking

MLflow records the final model parameters, evaluation metrics and supporting artifacts retrospectively.

## Ethical Considerations and Limitations

- Historical data may not represent current credit markets.
- Demographic variables are excluded from predictive features.
- Fairness disparities remain across demographic groups.
- SHAP explanations describe model behaviour, not causation.
- Estimated financial benefits depend on hypothetical costs.
- Initial exploratory analysis used the full dataset before splitting.
- The system is an academic prototype, not an automated lending or rejection system.
- External validation and regulatory assessment are required before real-world deployment.

## Academic Context

M516 Business Project in Big Data and AI

Gisma University of Applied Sciences
