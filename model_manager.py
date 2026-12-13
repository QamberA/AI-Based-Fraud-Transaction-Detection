from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib
import numpy as np
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, f1_score, precision_score,
    recall_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import GridSearchCV
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier


MODEL_PATH = Path(__file__).with_name('trained_models.pkl')
BUNDLE_VERSION = 2
PRIMARY_MODEL = 'Random Forest'


class ModelManager:
    def __init__(self, model_path=MODEL_PATH, load_existing=True):
        self.models = {
            'ANN (Neural Network)': MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, random_state=42),
            'Decision Tree': DecisionTreeClassifier(max_depth=10, random_state=42),
            'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
            'Gaussian Naive Bayes': GaussianNB(),
            PRIMARY_MODEL: RandomForestClassifier(n_jobs=2, random_state=42),
        }
        self.param_grids = {
            'Decision Tree': {'max_depth': [5, 10, 20]},
            'Logistic Regression': {'C': [0.1, 1.0, 10.0], 'solver': ['lbfgs', 'liblinear']},
        }
        self.trained = False
        self.load_error = None
        self.model_path = Path(model_path)
        self.preprocessor = None
        self.background = None
        self.results = {}
        self.vote_results = None
        self.source_description = None
        self.holdout_size = 0
        self.holdout_fraud = 0
        if load_existing:
            self.load_models()

    def train(self, data_manager, filepath=None, report=None):
        def update(message, progress):
            if report is not None:
                report(message, progress)

        update('Preparing transaction data', 0.05)
        X_train, X_test, y_train, y_test = data_manager.split_training_data(filepath)
        update(f'Data source: {data_manager.source_description}', 0.15)
        preprocessor = data_manager.build_preprocessor()
        train_matrix = self.train_all(X_train, y_train, update, preprocessor=preprocessor)
        update('Evaluating the holdout set', 0.80)
        self.results, self.vote_results = self.evaluate_all_with_votes(preprocessor.transform(X_test), y_test)
        self.preprocessor = preprocessor
        rng = np.random.default_rng(42)
        sample = rng.choice(len(X_train), size=min(len(X_train), 100), replace=False)
        self.background = train_matrix[sample]
        self.source_description = data_manager.source_description
        self.holdout_size = len(y_test)
        self.holdout_fraud = int(y_test.sum())
        update('Saving models and preprocessing', 0.95)
        self.save_models()
        data_manager.preprocessor = preprocessor
        self.trained = True

    def train_all(self, X_train, y_train, report=None, *, preprocessor=None):
        train_matrix = X_train if preprocessor is None else preprocessor.fit_transform(X_train)
        for index, (name, model) in enumerate(self.models.items()):
            if report is not None:
                report(f'Training {name}', 0.20 + index * 0.11)
            grid = self.param_grids.get(name)
            if grid:
                pipeline = Pipeline([
                    ('preprocessor', 'passthrough' if preprocessor is None else clone(preprocessor)),
                    ('classifier', model),
                ])
                param_grid = {f'classifier__{key}': values for key, values in grid.items()}
                search = GridSearchCV(pipeline, param_grid, cv=3, scoring='average_precision', n_jobs=2)
                search.fit(X_train, y_train)
                self.models[name] = search.best_estimator_.named_steps['classifier']
            else:
                model.fit(train_matrix, y_train)
        if preprocessor is None:
            self.trained = True
        return train_matrix

    @staticmethod
    def classification_metrics(y_test, predictions):
        return {
            'Accuracy': accuracy_score(y_test, predictions),
            'Precision': precision_score(y_test, predictions, zero_division=0),
            'Recall': recall_score(y_test, predictions, zero_division=0),
            'F1-Score': f1_score(y_test, predictions, zero_division=0),
            'Confusion Matrix': confusion_matrix(y_test, predictions, labels=[0, 1]),
        }

    def evaluate_all(self, X_test, y_test):
        results, _ = self.evaluate_all_with_votes(X_test, y_test)
        return results

    def evaluate_all_with_votes(self, X_test, y_test):
        results = {}
        flagged = np.zeros(len(y_test), dtype=bool)
        for name, model in self.models.items():
            predictions = model.predict(X_test)
            scores = model.predict_proba(X_test)[:, 1]
            flagged |= predictions == 1
            fpr, tpr, _ = roc_curve(y_test, scores)
            results[name] = {
                **self.classification_metrics(y_test, predictions),
                'Average Precision': average_precision_score(y_test, scores),
                'AUC': roc_auc_score(y_test, scores),
                'FPR': fpr,
                'TPR': tpr,
            }
        return results, self.classification_metrics(y_test, flagged)

    def predict(self, X_input):
        return {
            name: {
                'prediction': int(model.predict(X_input)[0]),
                'probability': float(model.predict_proba(X_input)[0, 1]),
            }
            for name, model in self.models.items()
        }

    def save_models(self):
        bundle = {
            'version': BUNDLE_VERSION,
            'models': self.models,
            'preprocessor': self.preprocessor,
            'background': self.background,
            'results': self.results,
            'vote_results': self.vote_results,
            'source_description': self.source_description,
            'holdout_size': self.holdout_size,
            'holdout_fraud': self.holdout_fraud,
        }
        with NamedTemporaryFile(dir=self.model_path.parent, suffix='.pkl', delete=False) as temp:
            temp_path = Path(temp.name)
        try:
            joblib.dump(bundle, temp_path, compress=3)
            temp_path.replace(self.model_path)
        finally:
            temp_path.unlink(missing_ok=True)

    def load_models(self):
        if not self.model_path.is_file():
            return
        try:
            bundle = joblib.load(self.model_path)
            if not isinstance(bundle, dict) or bundle.get('version') != BUNDLE_VERSION:
                self.load_error = 'Older saved models found. Train once to enable transaction analysis.'
                return
            models = bundle['models']
            if set(models) != set(self.models) or bundle['preprocessor'] is None:
                raise ValueError('Incomplete saved model bundle')
            self.preprocessor = bundle['preprocessor']
            self.background = bundle['background']
            self.results = bundle['results']
            self.vote_results = bundle['vote_results']
            self.source_description = bundle['source_description']
            self.holdout_size = bundle['holdout_size']
            self.holdout_fraud = bundle['holdout_fraud']
            self.models = models
            self.trained = True
        except Exception as exc:
            self.load_error = f'Saved models could not be loaded. Retrain to continue. ({exc})'

    def get_explanation(self, X_input):
        import matplotlib.pyplot as plt
        import pandas as pd
        import shap

        names = self.preprocessor.get_feature_names_out()
        background = pd.DataFrame(self.background, columns=names)
        transaction = pd.DataFrame(X_input, columns=names)
        explainer = shap.LinearExplainer(self.models['Logistic Regression'], background)
        values = explainer(transaction)
        figure = shap.plots.waterfall(values[0], max_display=10, show=False).figure
        figure.tight_layout()
        plt.close(figure)
        return figure
