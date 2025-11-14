from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


def _ensure_2d_array(x: np.ndarray) -> np.ndarray:
    if x.ndim == 1:
        return x.reshape(-1, 1)
    return x


def _add_intercept_column(features: np.ndarray) -> np.ndarray:
    ones = np.ones((features.shape[0], 1), dtype=features.dtype)
    return np.concatenate([ones, features], axis=1)


def _r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = y_true.ravel()
    y_pred = y_pred.ravel()

    # Handle the constant y case following scikit-learn semantics
    if np.allclose(y_true, y_true.mean()):
        residual_sum_squares = float(np.sum((y_true - y_pred) ** 2))
        return 1.0 if math.isclose(residual_sum_squares, 0.0, rel_tol=0.0, abs_tol=1e-12) else 0.0

    total_sum_squares = float(np.sum((y_true - y_true.mean()) ** 2))
    residual_sum_squares = float(np.sum((y_true - y_pred) ** 2))
    return 1.0 - residual_sum_squares / total_sum_squares


@dataclass
class LinearRegression:
    """Simple Linear Regression with optional L2 regularization and two solvers.

    Parameters
    ----------
    fit_intercept: Whether to include an intercept term.
    solver: 'normal' (closed-form) or 'gd' (mini-batch gradient descent).
    alpha: L2 regularization strength (Ridge). Not applied to the intercept.
    learning_rate: Step size for gradient descent when solver='gd'.
    max_iter: Maximum number of epochs for gradient descent.
    batch_size: Mini-batch size for gradient descent. None or <= 0 means full-batch.
    tol: Early-stopping tolerance on loss improvement for gradient descent.
    random_state: Seed for shuffling when using mini-batches.
    """

    fit_intercept: bool = True
    solver: str = "normal"  # 'normal' or 'gd'
    alpha: float = 0.0
    learning_rate: float = 0.01
    max_iter: int = 1000
    batch_size: Optional[int] = None
    tol: float = 1e-6
    random_state: Optional[int] = None

    # Learned parameters
    coef_: Optional[np.ndarray] = None  # shape: (n_features,)
    intercept_: Optional[float] = None
    n_features_in_: Optional[int] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LinearRegression":
        """Fit the model to features X and target y.

        X: shape (n_samples, n_features)
        y: shape (n_samples,) or (n_samples, 1)
        """
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).ravel()

        if X.ndim != 2:
            raise ValueError("X must be a 2D array")
        if X.shape[0] != y.shape[0]:
            raise ValueError("X and y must have the same number of samples")

        self.n_features_in_ = X.shape[1]

        if self.solver not in {"normal", "gd"}:
            raise ValueError("solver must be 'normal' or 'gd'")

        if self.solver == "normal":
            weights = self._fit_closed_form(X, y)
        else:
            weights = self._fit_gradient_descent(X, y)

        if self.fit_intercept:
            self.intercept_ = float(weights[0])
            self.coef_ = weights[1:].copy()
        else:
            self.intercept_ = 0.0
            self.coef_ = weights.copy()

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict target values for X.

        Returns array of shape (n_samples,).
        """
        self._check_is_fitted()
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2:
            raise ValueError("X must be a 2D array")
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {X.shape[1]} features, expected {self.n_features_in_}"
            )

        if self.fit_intercept:
            X_eff = _add_intercept_column(X)
            weights = np.concatenate(([self.intercept_], self.coef_))
        else:
            X_eff = X
            weights = self.coef_

        return X_eff @ weights

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """R^2 score of the model on the given data."""
        y_pred = self.predict(X)
        return _r2_score(np.asarray(y), y_pred)

    # ------------------- Internal helpers -------------------
    def _fit_closed_form(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        X_eff = _add_intercept_column(X) if self.fit_intercept else X
        n_features_eff = X_eff.shape[1]

        if self.alpha > 0.0:
            # Ridge: (X^T X + alpha * L) w = X^T y
            # L is identity but with zero for the intercept coefficient
            L = np.eye(n_features_eff, dtype=np.float64)
            if self.fit_intercept:
                L[0, 0] = 0.0
            XtX = X_eff.T @ X_eff
            XtY = X_eff.T @ y
            A = XtX + self.alpha * L
            weights = np.linalg.solve(A, XtY)
        else:
            # Use pseudo-inverse for numerical stability
            weights = np.linalg.pinv(X_eff) @ y

        return weights

    def _fit_gradient_descent(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        X_eff = _add_intercept_column(X) if self.fit_intercept else X
        n_samples, n_features_eff = X_eff.shape

        rng = np.random.default_rng(self.random_state)

        weights = np.zeros(n_features_eff, dtype=np.float64)
        previous_loss: Optional[float] = None

        batch_size = self.batch_size if self.batch_size and self.batch_size > 0 else n_samples

        for _ in range(self.max_iter):
            indices = rng.permutation(n_samples)

            # Mini-batch loop
            for start in range(0, n_samples, batch_size):
                end = min(start + batch_size, n_samples)
                batch_idx = indices[start:end]
                X_batch = X_eff[batch_idx]
                y_batch = y[batch_idx]

                predictions = X_batch @ weights
                errors = predictions - y_batch
                m = float(len(y_batch))

                # Gradient of MSE: (2/m) * X^T (Xw - y)
                gradient = (2.0 / m) * (X_batch.T @ errors)

                # L2 regularization (exclude intercept)
                if self.alpha > 0.0:
                    reg_vector = weights.copy()
                    if self.fit_intercept:
                        reg_vector[0] = 0.0
                    gradient += (2.0 * self.alpha / m) * reg_vector

                weights -= self.learning_rate * gradient

            # Compute loss for early stopping after each epoch
            epoch_predictions = X_eff @ weights
            epoch_errors = epoch_predictions - y
            m_all = float(len(y))
            loss = (epoch_errors @ epoch_errors) / m_all
            if self.alpha > 0.0:
                reg_vector = weights.copy()
                if self.fit_intercept:
                    reg_vector[0] = 0.0
                loss += self.alpha * float(reg_vector @ reg_vector) / m_all

            if previous_loss is not None and previous_loss - loss < self.tol:
                break
            previous_loss = loss

        return weights

    def _check_is_fitted(self) -> None:
        if self.coef_ is None or self.intercept_ is None or self.n_features_in_ is None:
            raise RuntimeError("This LinearRegression instance is not fitted yet. Call 'fit' first.")


if __name__ == "__main__":
    # Quick sanity check with synthetic data
    rng = np.random.default_rng(42)
    n = 200
    X_demo = rng.normal(size=(n, 3))
    true_coef = np.array([2.0, -3.0, 0.5])
    true_intercept = 1.5
    noise = rng.normal(scale=0.1, size=n)
    y_demo = X_demo @ true_coef + true_intercept + noise

    # Closed-form
    lr_closed = LinearRegression(fit_intercept=True, solver="normal", alpha=0.0)
    lr_closed.fit(X_demo, y_demo)
    print("Closed-form coef:", lr_closed.coef_)
    print("Closed-form intercept:", lr_closed.intercept_)
    print("R^2 (closed-form):", lr_closed.score(X_demo, y_demo))

    # Gradient Descent
    lr_gd = LinearRegression(
        fit_intercept=True,
        solver="gd",
        alpha=0.0,
        learning_rate=0.05,
        max_iter=2000,
        batch_size=32,
        tol=1e-8,
        random_state=0,
    )
    lr_gd.fit(X_demo, y_demo)
    print("GD coef:", lr_gd.coef_)
    print("GD intercept:", lr_gd.intercept_)
    print("R^2 (gd):", lr_gd.score(X_demo, y_demo))
