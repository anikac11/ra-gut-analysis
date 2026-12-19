"""Logistic regression with L2 regularization, in NumPy.

Shapes: X is (m, n), y is (m,), w is (n,), b is a number.
"""
import numpy as np


def sigmoid(z):
    """Logistic function: 1 / (1 + e^(-z))."""
    raise NotImplementedError


def compute_cost(X, y, w, b, *argv):
    """Average logistic loss over the m rows of X."""
    raise NotImplementedError


def compute_cost_reg(X, y, w, b, lambda_=1):
    """Logistic loss plus the L2 penalty lambda_ / (2m) * sum(w^2)."""
    raise NotImplementedError


def compute_gradient_reg(X, y, w, b, lambda_=1):
    """Gradient of compute_cost_reg. Returns dj_db, dj_dw."""
    raise NotImplementedError


def gradient_descent(X, y, w_in, b_in, cost_function, gradient_function, alpha, num_iters, lambda_, verbose=True):
    """Batch gradient descent. Returns w, b, J_history, w_history."""
    w = w_in.copy()
    b = b_in
    J_history, w_history = [], []
    for i in range(num_iters):
        dj_db, dj_dw = gradient_function(X, y, w, b, lambda_)
        w = w - alpha * dj_dw
        b = b - alpha * dj_db
        J_history.append(cost_function(X, y, w, b, lambda_))
        if i % max(1, num_iters // 10) == 0 or i == num_iters - 1:
            w_history.append(w.copy())
            if verbose:
                print(f"Iteration {i:4d}: Cost {J_history[-1]:8.4f}")
    return w, b, J_history, w_history


def predict_proba(X, w, b):
    """Probability of the positive class (RA) for each row of X."""
    raise NotImplementedError


def predict(X, w, b):
    """0/1 predictions with a cutoff of 0.5."""
    raise NotImplementedError
