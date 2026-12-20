"""Feature preparation: log transform and z-score scaling."""
import numpy as np


def log_transform(X):
    """log10(X + 0.01), to put small and large bacteria shares on a similar scale."""
    return np.log10(X + 0.01)


def zscore_fit(X_train):
    """Mean and standard deviation of each column. A standard deviation of 0 becomes 1."""
    mu = np.mean(X_train, axis=0)
    sigma = np.std(X_train, axis=0)
    sigma[sigma == 0] = 1
    return mu, sigma


def zscore_apply(X, mu, sigma):
    """(X - mu) / sigma."""
    return (X - mu) / sigma
