# CreditRisk AI - Model Card

## Model Details

XGBoost binary classifier with a validation-selected decision threshold of 0.18.

## Intended Use

Credit default risk screening and manual review prioritization.

## Out-of-Scope Use

Automatic credit rejection or production lending decisions without appropriate validation and governance.

## Training Data

UCI Default of Credit Card Clients, Taiwan, 2005.

## Data Splits

- Training: 17,914 records
- Validation: 6,007 records
- Testing: 6,079 records

Group-aware stratified splitting prevents identical predictive profiles from crossing dataset partitions.

## Evaluation

- ROC-AUC: 0.7821
- Recall: 73.17%
- Precision: 39.92%
- Estimated cost reduction: 51.14%

## Explainability

SHAP global and individual explanations.

## Fairness

Sex, age, education and marriage are excluded from predictive features but retained separately for fairness evaluation. Group disparities remain.

## Limitations

Historical dataset, hypothetical costs, limited external validity and no prospective deployment evaluation.

Initial exploratory analysis used the full dataset before splitting. Model selection and threshold optimization subsequently used training and validation data.
