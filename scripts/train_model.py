import pandas as pd
import numpy as np
import json
import joblib

from sklearn.model_selection import train_test_split
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, RobustScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
)


class FeatureBuilder(BaseEstimator, TransformerMixin):
    """
    Custom transformer that engineers additional features from the Titanic dataset.

    - Computes `FamilySize` as the total number of family members on board.
    - Computes `IsAlone` as a categorical flag indicating if the passenger traveled alone.
    - Applies a log-transform to the Fare (handles zeros) and drops the original Fare.
    - Ensures Pclass is treated as a string (categorical) rather than numeric.
    """

    def fit(self, X, y=None):
        # Stateless transformer; nothing to fit.
        return self

    def transform(self, X):
        X = X.copy()
        # Family features
        if 'SibSp' in X.columns and 'Parch' in X.columns:
            X['FamilySize'] = X['SibSp'].fillna(0) + X['Parch'].fillna(0) + 1
            # treat IsAlone as a string so that OneHotEncoder encodes it
            X['IsAlone'] = (X['FamilySize'] == 1).astype(str)
        # Log Fare (handles zeros gracefully)
        if 'Fare' in X.columns:
            X['Fare_log'] = np.log1p(X['Fare'])
            X = X.drop(columns=['Fare'])
        # Pclass should be categorical
        if 'Pclass' in X.columns:
            X['Pclass'] = X['Pclass'].astype(str)
        return X


def main():
    """Entry point for training the Titanic survival prediction model."""
    # Load the cleaned dataset
    df = pd.read_csv('data/titanic.csv')

    # Basic cleaning: drop duplicates and heavy missing column Cabin if present
    df = df.drop_duplicates()
    if 'Cabin' in df.columns:
        df = df.drop(columns=['Cabin'])

    target_col = 'Survived'
    drop_cols = [c for c in ['PassengerId', 'Name', 'Ticket'] if c in df.columns]
    X = df.drop(columns=drop_cols + [target_col])
    y = df[target_col].astype(int)

    # Train/test split with stratification
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Define preprocessing pipeline
    preprocess = Pipeline([
        ('feat', FeatureBuilder()),
        ('ct', ColumnTransformer([
            ('num', Pipeline([
                ('imputer', SimpleImputer(strategy='median')),
                ('scaler', RobustScaler()),
            ]), ['Age', 'Fare_log', 'FamilySize', 'SibSp', 'Parch']),
            ('cat', Pipeline([
                ('imputer', SimpleImputer(strategy='most_frequent')),
                ('onehot', OneHotEncoder(handle_unknown='ignore', sparse=False)),
            ]), ['Sex', 'Pclass', 'Embarked', 'IsAlone']),
        ], remainder='drop')),
    ])

    # Combine preprocess with classifier
    clf = Pipeline([
        ('prep', preprocess),
        ('model', LogisticRegression(max_iter=500, class_weight='balanced', solver='lbfgs')),
    ])

    # Fit model
    clf.fit(X_train, y_train)

    # Evaluate on test set
    proba = clf.predict_proba(X_test)[:, 1]
    pred_05 = (proba >= 0.5).astype(int)
    acc = accuracy_score(y_test, pred_05)
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_test, pred_05, average='binary', zero_division=0
    )
    roc_auc = roc_auc_score(y_test, proba)
    pr_auc = average_precision_score(y_test, proba)

    # Find best threshold for F1 on test data (for reference)
    precision_vals, recall_vals, thresholds = precision_recall_curve(y_test, proba)
    f1_vals = (2 * precision_vals[1:] * recall_vals[1:]) / (
        precision_vals[1:] + recall_vals[1:] + 1e-12
    )
    best_idx = int(np.argmax(f1_vals))
    best_thr = float(thresholds[best_idx])
    pred_best = (proba >= best_thr).astype(int)
    acc_b = accuracy_score(y_test, pred_best)
    prec_b, rec_b, f1_b, _ = precision_recall_fscore_support(
        y_test, pred_best, average='binary', zero_division=0
    )

    # Save model pipeline
    joblib.dump(clf, 'models/titanic_pipeline.joblib')

    # Save threshold information
    with open('models/threshold.json', 'w') as f:
        json.dump({'default_threshold': 0.5, 'best_f1_threshold': best_thr}, f)

    # Save metrics
    metrics = {
        'acc@0.5': acc,
        'precision@0.5': prec,
        'recall@0.5': rec,
        'f1@0.5': f1,
        'roc_auc': roc_auc,
        'pr_auc': pr_auc,
        'best_f1_threshold': best_thr,
        'acc@best_f1': acc_b,
        'precision@best_f1': prec_b,
        'recall@best_f1': rec_b,
        'f1@best_f1': f1_b,
    }
    with open('models/metrics.json', 'w') as f:
        json.dump(metrics, f, indent=4)

    print('Training complete. Metrics saved to models/metrics.json')


if __name__ == '__main__':
    main()