"""Pipeline helpers: prepare features, fit the model, evaluate over repeated splits."""
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

from src.logreg import compute_cost_reg, compute_gradient_reg, gradient_descent, predict_proba
from src.prep import log_transform, zscore_fit, zscore_apply


def prepare(train, test, cols, log=True):
    """Scaled NumPy arrays Xtr, Xte for the columns `cols`. Scaling uses the training set only."""
    raise NotImplementedError


def fit(Xtr, ytr, lambda_, alpha=0.1, num_iters=2000, verbose=False):
    """Gradient descent from w = 0, b = 0. Returns w, b, J_history."""
    raise NotImplementedError


def evaluate(data, cols, lambda_, log=True, seeds=(0, 1, 2, 3, 4)):
    """Mean, lowest and highest test AUC over stratified 80/20 splits, one per seed."""
    raise NotImplementedError
