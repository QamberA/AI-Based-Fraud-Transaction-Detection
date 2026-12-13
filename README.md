# Sentinel AI Financial Fraud Detection

Sentinel AI is a Python desktop application for comparing fraud classifiers and reviewing individual mobile-money transactions. It compares a neural network, decision tree, logistic regression, Gaussian Naive Bayes, and Random Forest.

Random Forest supplies the model verdict. The transaction screen displays all five scores and asks for a balance review when the recorded amounts do not reconcile. A SHAP waterfall explains the logistic regression score.

## Run on Windows

Use Python 3.14. In PowerShell, run:

```powershell
git clone https://github.com/QamberA/AI-Based-Fraud-Transaction-Detection.git
cd AI-Based-Fraud-Transaction-Detection
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe index.py
```

The included `trained_models.pkl` restores the fitted preprocessor, five classifiers, and saved evaluation results. To retrain on the original data, download the [PaySim dataset](https://www.kaggle.com/datasets/ealaxi/paysim1), place its CSV beside `index.py` as `financial_data.csv`, and choose **Retrain models**. The CSV is ignored by Git. When it is missing, retraining uses generated demo data.

## Evaluation

On the 20,000-transaction holdout, Random Forest caught 23 of 23 fraud cases with one false alert. Across 920,776 transactions from later simulated hours, it caught 440 of 460 with two false alerts.

See the [final project report](Final-Report.docx) and [project tracker](PROJECT_TASKS.md) for the complete results, limitations, and demonstration cases.

## Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -v
```
