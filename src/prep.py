"""Feature preparation: log transform and z-score scaling."""
import numpy as np


def log_transform(X):
    """log10(X + 0.01), to put small and large bacteria shares on a similar scale."""
    raise NotImplementedError


def zscore_fit(X_train):
    """Mean and standard deviation of each column. A standard deviation of 0 becomes 1."""
    raise NotImplementedError


def zscore_apply(X, mu, sigma):
    """(X - mu) / sigma."""
    raise NotImplementedError
