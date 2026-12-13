from pathlib import Path

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer


DATA_PATH = Path(__file__).with_name('financial_data.csv')
TRAINING_ROW_LIMIT = 100_000

class DataManager:
    def __init__(self):
        self.preprocessor = None
        self.source_description = None
        self.numeric_features = ['step', 'amount', 'oldbalanceOrg', 'newbalanceOrig', 'oldbalanceDest', 'newbalanceDest']
        self.categorical_features = ['type']
        self.balance_features = ['errorBalanceOrig', 'errorBalanceDest']

    def generate_synthetic_data(self, n_samples=5000):
        """Generates realistic synthetic financial transaction data with logical patterns."""
        np.random.seed(42)
        
        # 1. Generate SAFE transactions (90% of data)
        n_safe = int(n_samples * 0.9)
        safe_data = {
            'step': np.random.randint(1, 744, n_safe), # 1 month of hours
            'type': np.random.choice(['PAYMENT', 'CASH_IN', 'DEBIT', 'CASH_OUT', 'TRANSFER'], n_safe, p=[0.4, 0.2, 0.1, 0.15, 0.15]),
            'amount': np.random.exponential(scale=1000, size=n_safe),
            'oldbalanceOrg': np.random.uniform(0, 50000, n_safe),
            'newbalanceOrig': np.zeros(n_safe),
            'oldbalanceDest': np.random.uniform(0, 50000, n_safe),
            'newbalanceDest': np.zeros(n_safe),
            'isFraud': np.zeros(n_safe, dtype=int)
        }
        
        # Calculate correct balances for safe transactions
        for i in range(n_safe):
            if safe_data['type'][i] in ['PAYMENT', 'DEBIT', 'CASH_OUT', 'TRANSFER']:
                 # Money leaving origin
                 safe_data['newbalanceOrig'][i] = max(0, safe_data['oldbalanceOrg'][i] - safe_data['amount'][i])
                 safe_data['newbalanceDest'][i] = safe_data['oldbalanceDest'][i] + safe_data['amount'][i]
            else:
                 # Money entering origin (CASH_IN)
                 safe_data['newbalanceOrig'][i] = safe_data['oldbalanceOrg'][i] + safe_data['amount'][i]
                 safe_data['newbalanceDest'][i] = max(0, safe_data['oldbalanceDest'][i] - safe_data['amount'][i])

        # 2. Generate FRAUD transactions (10% of data)
        n_fraud = n_samples - n_safe
        fraud_data = {
            'step': np.random.randint(1, 744, n_fraud),
            'type': np.random.choice(['CASH_OUT', 'TRANSFER'], n_fraud), # Fraud mostly happens here
            'amount': np.random.uniform(10000, 1000000, n_fraud),
            'oldbalanceOrg': np.random.uniform(10000, 1000000, n_fraud),
            'newbalanceOrig': np.zeros(n_fraud), # Fraudsters often empty accounts
            'oldbalanceDest': np.random.uniform(0, 10000, n_fraud),
            'newbalanceDest': np.zeros(n_fraud), # Destination often hides the money trail
            'isFraud': np.ones(n_fraud, dtype=int)
        }
        
        # Pattern: Fraud amount often equals the exact old balance (Account Takeover)
        fraud_data['amount'] = fraud_data['oldbalanceOrg'] 
        
        df_safe = pd.DataFrame(safe_data)
        df_fraud = pd.DataFrame(fraud_data)
        
        return pd.concat([df_safe, df_fraud]).sample(frac=1).reset_index(drop=True)

    def load_and_preprocess(self, filepath=None):
        X_train, X_test, y_train, y_test = self.split_training_data(filepath)
        self.preprocessor = self.build_preprocessor()
        return self.preprocessor.fit_transform(X_train), self.preprocessor.transform(X_test), y_train, y_test

    def split_training_data(self, filepath=None):
        path = Path(filepath) if filepath else None
        if path is not None and path.exists():
            try:
                df = pd.read_csv(path, nrows=TRAINING_ROW_LIMIT)
            except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeError, OSError) as exc:
                raise ValueError(f'Could not read {path.name}. Provide a readable CSV with a header.') from exc
            self.source_description = f'{path.name} ({len(df):,} transactions)'
        else:
            df = self.generate_synthetic_data()
            self.source_description = f'Synthetic data ({len(df):,} transactions)'

        required = self.numeric_features + self.categorical_features + ['isFraud']
        missing = [name for name in required if name not in df.columns]
        if missing:
            raise ValueError(f'Missing CSV columns: {", ".join(missing)}.')
        y = df['isFraud']
        if not y.isin([0, 1]).all():
            raise ValueError('The isFraud column must contain only 0 (legitimate) or 1 (fraud).')
        counts = y.value_counts()
        if any(counts.get(label, 0) < 5 for label in (0, 1)):
            raise ValueError('Training requires at least 5 legitimate and 5 fraudulent transactions.')
        for name in self.numeric_features:
            try:
                values = pd.to_numeric(df[name])
            except (TypeError, ValueError) as exc:
                raise ValueError(f'CSV column {name} must contain numbers or blank values.') from exc
            if np.isinf(values).any():
                raise ValueError(f'CSV column {name} must contain finite numbers or blank values.')
            df[name] = values
        self.validate_amount_and_step(df)
        features = self.prepare_features(df)
        return train_test_split(features, y.astype(int), test_size=0.2, random_state=42, stratify=y)

    @staticmethod
    def validate_amount_and_step(frame):
        if (frame['amount'] < 0).any():
            raise ValueError('Amount must be zero or greater.')
        step = frame['step'].dropna()
        if ((step < 0) | (step % 1 != 0)).any():
            raise ValueError('Hour / step must be a non-negative whole number.')

    def prepare_features(self, transactions):
        features = transactions[self.numeric_features + self.categorical_features].copy()
        # CASH_IN adds money to the origin and subtracts it from the destination.
        outgoing = features['amount'].where(features['type'].ne('CASH_IN'), -features['amount'])
        features['errorBalanceOrig'] = features['newbalanceOrig'] + outgoing - features['oldbalanceOrg']
        features['errorBalanceDest'] = features['oldbalanceDest'] + outgoing - features['newbalanceDest']
        return features

    def balance_warnings(self, transaction):
        """Check recorded balances against a simple two-account movement."""
        features = self.prepare_features(pd.DataFrame([transaction])).iloc[0]
        warnings = []
        for role, before, after, adjustment in (
            ('Sender', 'oldbalanceOrg', 'newbalanceOrig', -features['errorBalanceOrig']),
            ('Recipient', 'oldbalanceDest', 'newbalanceDest', features['errorBalanceDest']),
        ):
            old, new = transaction[before], transaction[after]
            if old == 0 and new == 0:
                continue  # A zero-to-zero pair gives no evidence of a recorded balance movement.
            expected = new + adjustment
            if old >= 0 and new == 0 and expected < 0:
                continue  # The data can floor a depleted balance at zero.
            if not np.isclose(adjustment, 0, rtol=0, atol=0.01000001):
                warnings.append(f'{role} balance changed by {new - old:+,.2f}. '
                                f'Expected {expected - old:+,.2f} for this entry.')
        return warnings

    def build_preprocessor(self):
        numeric_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median', keep_empty_features=True)),
            ('scaler', StandardScaler())
        ])
        
        categorical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='constant', fill_value='UNKNOWN')),
            ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ])

        return ColumnTransformer(transformers=[
            ('num', numeric_transformer, self.numeric_features + self.balance_features),
            ('cat', categorical_transformer, self.categorical_features)
        ])

    def process_input(self, input_dict):
        """Prepares a single user input for the AI."""
        df = pd.DataFrame([input_dict])
        if not np.isfinite(df[self.numeric_features]).to_numpy().all():
            raise ValueError('Enter a finite number in each transaction field.')
        self.validate_amount_and_step(df)
        return self.preprocessor.transform(self.prepare_features(df))
