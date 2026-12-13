# Sentinel AI project tracker

Target submission date: 14 December 2026.

The submission demo should let someone train five classifiers, compare their results, enter a transaction, and restart the app with the trained system ready to use.

## 1. Add two classifiers

- [x] Add Gaussian Naive Bayes (`GaussianNB`) and Random Forest (`RandomForestClassifier`). Keep the neural network, decision tree, and logistic regression available.
- [x] Train and evaluate all five on the same stratified holdout split. Use a fixed random seed for Random Forest so results are reproducible.
- [x] Show all five models in the analytics and prediction views, including all five confusion matrices.
- [x] Compare fraud precision, recall, F1, accuracy, ROC AUC, and average precision. Keep the previous any-model rule in analytics as a comparison.

## 2. Close the gaps in the current workflow

- [x] Save the fitted preprocessor, models, evaluation results, and explanation baseline together. Verify that predictions work after a restart. Prompt users with older model files to train once.
- [x] Use a reproducible sample of training rows as the SHAP baseline and derive feature names from the fitted preprocessor.
- [x] Repair the model test so it preprocesses its input and writes to a temporary directory.
- [x] Make the training log identify the data source. Verify CSV loading and synthetic fallback.
- [x] Fix the dependency conflict between the original SHAP pin and Python 3.14.

## 3. Refresh the desktop UI

- [x] Update the dashboard with clearer training controls, visible progress, and a status summary.
- [x] Show a five-model metrics table, ROC curves, and confusion matrices for each model and the combined flagging rule.
- [x] Use Random Forest for the overall verdict and show each model's verdict and fraud probability. Open the logistic regression SHAP explanation from this screen.
- [x] Open the app and check navigation, resizing, chart readability, and the training and prediction flows.

## Submission checks

- [x] Train all five models and record the actual holdout metrics.
- [x] Verify a normal transaction, a fraud-flagged transaction, and invalid numeric input through the desktop UI.
- [x] Restart the app and verify a prediction using the saved models and preprocessor.
- [x] Add the final models, results, and interface screenshots to [Final-Report.pdf](Final-Report.pdf). The two-page update follows the original report. The Word source is still the earlier version because Word export did not finish and the fallback renderer was unavailable.

## CSV holdout results

The run used the first 100,000 rows of `financial_data.csv` and a stratified 80/20 split with seed 42. The 20,000-row holdout contained 23 labeled fraud cases. Precision, recall, and F1 refer to the fraud class.

| Classifier | Accuracy | Fraud precision | Fraud recall | Fraud F1 | ROC AUC | Avg. precision | False positives |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Neural network | 99.895% | 62.50% | 21.74% | 32.26% | 0.995251 | 0.548947 | 3 |
| Decision tree | 99.965% | 78.57% | 95.65% | 86.27% | 0.978074 | 0.751603 | 6 |
| Logistic regression | 99.895% | 100.00% | 8.70% | 16.00% | 0.992820 | 0.363837 | 0 |
| Gaussian Naive Bayes | 65.685% | 0.32% | 95.65% | 0.64% | 0.946196 | 0.036959 | 6,862 |
| Random Forest | 99.995% | 95.83% | 100.00% | 97.87% | 0.999982 | 0.980327 | 1 |
| Any-model comparison | 65.685% | 0.33% | 100.00% | 0.67% | — | — | 6,863 |

Random Forest caught all 23 fraud cases and flagged one legitimate transaction. The any-model comparison caught all 23, with 6,863 false positives. An all-legitimate classifier would achieve 99.885% accuracy.

## Follow-up audit

The initial audit found that Gaussian Naive Bayes drove most false alerts under the any-model rule. Random Forest is now the primary verdict. Both training and prediction use transaction-direction-aware balance checks. CSV training checks required columns, fraud labels, valid numbers, and adequate class counts. Transaction inputs require a finite, non-negative amount and a non-negative whole-number hour. The decision tree and logistic regression now tune for average precision with preprocessing fitted in each cross-validation fold.

The fixed models were scored separately on three later CSV windows. All rows came after the original CSV training slice, which ends during hour 10. No later-window rows were used to fit the models or preprocessor.

| Hours | Transactions | Fraud cases | Random Forest caught | Random Forest false alerts | Random Forest avg. precision | Any-model caught | Any-model false alerts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 11–13 | 110,909 | 35 | 30 | 0 | 0.857188 | 34 | 44,325 |
| 14–24 | 354,629 | 116 | 108 | 1 | 0.929888 | 116 | 150,502 |
| 25–48 | 455,238 | 309 | 302 | 1 | 0.976742 | 309 | 200,404 |
| Total | 920,776 | 460 | 440 | 2 | — | 459 | 395,231 |

## Change log

| Date | Change | Verification |
| --- | --- | --- |
| 2026-12-13 | Created the tracker and recorded the models, code gaps, and planned UI changes. | Initial findings come from code review. Runtime checks are pending. |
| 2026-12-13 | Added both classifiers, repaired model persistence and SHAP, and refreshed all three desktop screens. | The model regression test passed. CSV training and the synthetic-data desktop smoke test passed. The verified CSV model bundle was saved for startup. |
| 2026-12-13 | Added the submission update to the report PDF. | Rendered and reviewed the two new pages. Verified that the 19 original page content streams were preserved. |
| 2026-12-13 | Retested the desktop app and audited classifier performance on later CSV rows. | Recorded the confirmed gaps and later-window results above. |
| 2026-12-13 | Fixed the audit findings and retrained all five models. | Three regression tests and a desktop retest passed. Verified that Random Forest controls the verdict when classifiers disagree. Updated the PDF with current results and screenshots. |
| 2026-12-13 | Redesigned the desktop interface with a charcoal sidebar, a light workspace, live summary cards, and side-by-side transaction details and results. | Checked the three screens, including the transaction form and verdict at minimum window size. Updated the submission PDF screenshots. |
| 2026-12-13 | Added a separate review result for balance mismatches and clear stale results when inputs change. | The reported CASH_IN of 500 with a recipient balance change from 50 to 5 shows a balance warning alongside the 1% Random Forest score. The CSV slice used for fitting and holdout contains 59 CASH_OUT fraud labels, 57 TRANSFER fraud labels, and zero fraud labels for CASH_IN, PAYMENT, or DEBIT. |

Check off tasks once verified. Record what changed, how it was checked, and any remaining issue in the change log.
