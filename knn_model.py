"""KNN classifier from scratch (binary classification) — vectorized."""

import numpy as np


class KNNClassifier:
    def __init__(self, k=3):
        self.k = k

    def fit(self, X, y):
        """Lazy learner — store training data."""
        self.X_train = np.asarray(X, dtype=float)
        self.y_train = np.asarray(y, dtype=int)

    def _predict_batch(self, X):
        # distances: (n_test, n_train)
        # ||a-b||^2 = ||a||^2 + ||b||^2 - 2 a·b
        X = np.asarray(X, dtype=float)
        xx = np.sum(X**2, axis=1, keepdims=True)
        yy = np.sum(self.X_train**2, axis=1)
        dists = np.sqrt(np.maximum(xx + yy - 2 * X @ self.X_train.T, 0.0))
        knn_idx = np.argpartition(dists, self.k, axis=1)[:, : self.k]
        knn_labels = self.y_train[knn_idx]
        # majority vote per row
        preds = np.array([np.bincount(row).argmax() for row in knn_labels])
        votes = knn_labels.mean(axis=1)
        return preds, votes

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        preds, _ = self._predict_batch(X)
        return preds

    def predict_proba_vote(self, X):
        """Return vote share for class 1 among k neighbors."""
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        _, votes = self._predict_batch(X)
        return votes
