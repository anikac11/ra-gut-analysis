"""Pipeline helpers: prepare features, fit the model, evaluate over repeated splits."""
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

from src.logreg import compute_cost_reg, compute_gradient_reg, gradient_descent, predict_proba
from src.prep import log_transform, zscore_fit, zscore_apply


def prepare(train, test, cols, log=True):
    """Scaled NumPy arrays Xtr, Xte for the columns `cols`. Scaling uses the training set only."""
    Xtr = train[cols].to_numpy(dtype=float)
    Xte = test[cols].to_numpy(dtype=float)
    if log:
        Xtr = log_transform(Xtr)
        Xte = log_transform(Xte)
    mu, sigma = zscore_fit(Xtr)
    Xtr = zscore_apply(Xtr, mu, sigma)
    Xte = zscore_apply(Xte, mu, sigma)
    return Xtr, Xte


def fit(Xtr, ytr, lambda_, alpha=0.1, num_iters=2000, verbose=False):
    """Gradient descent from w = 0, b = 0. Returns w, b, J_history."""
    w0 = np.zeros(Xtr.shape[1])
    w, b, J_history, _ = gradient_descent(Xtr, ytr, w0, 0.0, compute_cost_reg, compute_gradient_reg,
                                         alpha, num_iters, lambda_, verbose=verbose)
    return w, b, J_history


def evaluate(data, cols, lambda_, log=True, seeds=(0, 1, 2, 3, 4)):
    """Mean, lowest and highest test AUC over stratified 80/20 splits, one per seed."""
    aucs = []
    for s in seeds:
        train, test = train_test_split(data, test_size=0.2, stratify=data["y"], random_state=s)
        Xtr, Xte = prepare(train, test, cols, log=log)
        w, b, _ = fit(Xtr, train["y"].to_numpy(), lambda_)
        AUC = roc_auc_score(test["y"], predict_proba(Xte, w, b))
        aucs.append(AUC)
    return np.mean(aucs), np.min(aucs), np.max(aucs)
