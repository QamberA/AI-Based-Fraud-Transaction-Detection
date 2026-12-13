from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import joblib
import matplotlib
import numpy as np
import pandas as pd

from data_manager import DataManager
from model_manager import ModelManager


matplotlib.use('Agg')


class ModelManagerTest(unittest.TestCase):
    def test_training_prediction_explanation_and_reload(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'models.pkl'
            joblib.dump({'Decision Tree': None}, path)
            legacy = ModelManager(path)
            self.assertFalse(legacy.trained)
            self.assertIn('Train once', legacy.load_error)

            transaction = {
                'step': 1, 'type': 'TRANSFER', 'amount': 200000,
                'oldbalanceOrg': 200000, 'newbalanceOrig': 0,
                'oldbalanceDest': 4000, 'newbalanceDest': 0,
            }
            data = DataManager()
            manager = ModelManager(path, load_existing=False)
            manager.train(data)
            processed = data.process_input(transaction)
            predictions = manager.predict(processed)
            self.assertEqual(set(predictions), {
                'ANN (Neural Network)', 'Decision Tree', 'Logistic Regression',
                'Gaussian Naive Bayes', 'Random Forest',
            })
            self.assertEqual(set(manager.results), set(predictions))
            self.assertTrue(all(0 <= scores['Average Precision'] <= 1 for scores in manager.results.values()))
            self.assertEqual(manager.vote_results['Confusion Matrix'].sum(), manager.holdout_size)
            self.assertGreater(np.var(manager.background, axis=0).max(), 0)
            self.assertTrue(manager.get_explanation(processed).axes)

            reopened = ModelManager(path)
            self.assertTrue(reopened.trained, reopened.load_error)
            fresh_data = DataManager()
            fresh_data.preprocessor = reopened.preprocessor
            reopened_input = fresh_data.process_input(transaction)
            np.testing.assert_array_equal(reopened_input, processed)
            self.assertEqual(reopened.predict(reopened_input), predictions)
            self.assertTrue(reopened.get_explanation(reopened_input).axes)

            with self.assertRaisesRegex(ValueError, 'Amount must be zero or greater'):
                fresh_data.process_input({**transaction, 'amount': -1})
            with self.assertRaisesRegex(ValueError, 'non-negative whole number'):
                fresh_data.process_input({**transaction, 'step': 1.5})
            with self.assertRaisesRegex(ValueError, 'non-negative whole number'):
                fresh_data.process_input({**transaction, 'step': -1})

    def test_balance_discrepancies_use_transaction_direction(self):
        records = pd.DataFrame([
            {'type': 'CASH_IN', 'step': 1, 'amount': 100, 'oldbalanceOrg': 900,
             'newbalanceOrig': 1000, 'oldbalanceDest': 1000, 'newbalanceDest': 900},
            {'type': 'TRANSFER', 'step': 1, 'amount': 100, 'oldbalanceOrg': 1000,
             'newbalanceOrig': 900, 'oldbalanceDest': 900, 'newbalanceDest': 1000},
        ])
        data = DataManager()
        features = data.prepare_features(records)
        np.testing.assert_array_equal(features[data.balance_features].to_numpy(), np.zeros((2, 2)))
        data.preprocessor = data.build_preprocessor().fit(features)
        np.testing.assert_array_equal(data.process_input(records.iloc[0].to_dict()),
                                      data.preprocessor.transform(features.iloc[:1]))

    def test_csv_validation_reports_actionable_errors(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'transactions.csv'
            data = DataManager()
            path.write_text('amount,type\n1,TRANSFER\n', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'Missing CSV columns'):
                data.split_training_data(path)
            rows = data.generate_synthetic_data(100)
            rows.head(1).to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, 'at least 5 legitimate and 5 fraudulent'):
                data.split_training_data(path)
            rows.assign(isFraud=2).to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, 'isFraud column must contain only 0'):
                data.split_training_data(path)
            rows.assign(amount='invalid').to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, 'column amount must contain numbers'):
                data.split_training_data(path)

    def test_balance_review_flags_mismatch_without_calling_it_fraud(self):
        data = DataManager()
        cash_in = {
            'step': 11, 'type': 'CASH_IN', 'amount': 500,
            'oldbalanceOrg': 0, 'newbalanceOrig': 500,
            'oldbalanceDest': 50, 'newbalanceDest': 5,
        }
        self.assertEqual(data.balance_warnings(cash_in), [
            'Recipient balance changed by -45.00. Expected -500.00 for this entry.',
        ])
        self.assertEqual(data.balance_warnings({**cash_in, 'oldbalanceDest': 900, 'newbalanceDest': 400}), [])
        self.assertEqual(data.balance_warnings({**cash_in, 'newbalanceDest': 0}), [])
        self.assertEqual(data.balance_warnings({**cash_in, 'oldbalanceDest': 0, 'newbalanceDest': 0}), [])
        self.assertEqual(data.balance_warnings({**cash_in, 'oldbalanceDest': 900, 'newbalanceDest': 400.01}), [])


if __name__ == '__main__':
    unittest.main()
