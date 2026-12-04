
import pandas as pd

from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


class ModelEvaluation:

    def __init__(self, X: pd.DataFrame, y: pd.Series, cv_splits):
        self.X = X
        self.y = y
        self.cv_splits = cv_splits

    def calculate_metrics(self, y_true, y_pred):

        return {
            "accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(
                y_true, y_pred, zero_division=0
            ),
            "recall": recall_score(
                y_true, y_pred, zero_division=0
            ),
            "f1": f1_score(
                y_true, y_pred, zero_division=0
            ),
            "f1_macro": f1_score(
                y_true, y_pred, average="macro",
                labels=[0, 1], zero_division=0
            )
        }

    def evaluate_model(self, model):

        results = []

        for fold, (train_idx, val_idx) in enumerate(
            self.cv_splits, start=1
        ):

            X_train = self.X.iloc[train_idx]
            y_train = self.y.iloc[train_idx]

            X_val = self.X.iloc[val_idx]
            y_val = self.y.iloc[val_idx]

            pipeline = clone(model)

            pipeline.fit(X_train, y_train)
            y_pred = pipeline.predict(X_val)

            metrics = self.calculate_metrics(y_val, y_pred)
            metrics["fold"] = fold

            results.append(metrics)

            print(
                f"Corte {fold} - "
                f"F1 macro: {metrics['f1_macro']:.4f}"
            )

        return pd.DataFrame(results)

    def evaluate_final(self, model, final_split):

        train_idx, test_idx = final_split

        X_train = self.X.iloc[train_idx]
        y_train = self.y.iloc[train_idx]

        X_test = self.X.iloc[test_idx]
        y_test = self.y.iloc[test_idx]

        pipeline = clone(model)

        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)

        metrics = self.calculate_metrics(y_test, y_pred)

        matrix = confusion_matrix(
            y_test, y_pred, labels=[0, 1]
        )

        return metrics, matrix
