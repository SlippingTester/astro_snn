"""Linear readout для reservoir computing (Этап 9).

Тонкая обёртка над sklearn.linear_model.LogisticRegression. Принимает
spike-counts vectors и labels, обучает классификатор, возвращает accuracy.

Использование:
    readout = LinearReadout()
    readout.fit(spike_counts_train, labels_train)
    accuracy = readout.score(spike_counts_test, labels_test)
"""
from __future__ import annotations

import numpy as np


class LinearReadout:
    """Linear classifier поверх spike-counts vectors.

    Parameters
    ----------
    C : float
        Inverse regularization strength (sklearn convention).
    max_iter : int
        Max iterations for solver.
    """

    def __init__(self, C: float = 1.0, max_iter: int = 1000):
        self.C = C
        self.max_iter = max_iter
        self._model = None

    def fit(self, X: np.ndarray, y: np.ndarray):
        """Обучить classifier. X: (N, D), y: (N,)."""
        from sklearn.linear_model import LogisticRegression
        self._model = LogisticRegression(
            C=self.C, max_iter=self.max_iter, solver="lbfgs"
        )
        self._model.fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("fit() not called")
        return self._model.predict(X)

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Accuracy на тестовых данных."""
        if self._model is None:
            raise RuntimeError("fit() not called")
        return float(self._model.score(X, y))

    def confusion_matrix(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Confusion matrix."""
        from sklearn.metrics import confusion_matrix
        if self._model is None:
            raise RuntimeError("fit() not called")
        pred = self.predict(X)
        return confusion_matrix(y, pred)
