# Sentinel AI workflows

## Training and evaluation

```mermaid
flowchart TD
    A[Read project CSV or generate demo transactions] --> B[Validate the records and calculate balance discrepancies]
    B --> C[Split into training data and a stratified holdout]
    C --> D[Fit preprocessing and five classifiers using the training data]
    D --> E[Evaluate all five classifiers on the same holdout]
    E --> F[Save classifiers, preprocessing, metrics and SHAP reference data together]
```

The decision tree and logistic regression use average precision for tuning. The preprocessing pipeline is fitted separately inside each cross-validation fold.

## Transaction review

```mermaid
flowchart TD
    A[Enter amount, type, hour and balances] --> B{Input valid?}
    B -->|No| C[Show input feedback]
    B -->|Yes| D[Calculate balance discrepancies and apply saved preprocessing]
    D --> E[Score the transaction with all five classifiers]
    D --> F[Check whether the recorded balances reconcile]
    E --> G[Show the Random Forest verdict and all five model scores]
    F --> G
    G --> H[Show a balance review message when recorded balances disagree]
```

The optional SHAP chart explains logistic regression. It uses a sample of training transactions as its reference.
