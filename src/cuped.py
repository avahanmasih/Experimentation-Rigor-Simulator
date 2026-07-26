"""
cuped.py
CUPED (Controlled-experiment Using Pre-Experiment Data) implementation, derived from scratch.
"""

import numpy as np


def compute_theta(X: np.ndarray, Y: np.ndarray) -> float:
    """
    Compute CUPED theta = Cov(X,Y) / Var(X).
    X: pre-experiment covariate (e.g. historical_spend)
    Y: outcome metric (e.g. revenue)
    """
    X = np.asarray(X)
    Y = np.asarray(Y)
    covariance = np.cov(X, Y, ddof=1)[0, 1]
    variance_x = np.var(X, ddof=1)
    return covariance / variance_x


def apply_cuped(X: np.ndarray, Y: np.ndarray, theta: float = None) -> dict:
    """
    Apply CUPED adjustment: Y_cuped = Y - theta*(X - X_mean).

    If theta not provided, computed from the given X, Y (pooled).
    Best practice: compute theta once on pooled/control data, apply to both groups.

    Returns dict with: theta, Y_cuped, X_mean
    """
    X = np.asarray(X)
    Y = np.asarray(Y)
    X_mean = X.mean()

    if theta is None:
        theta = compute_theta(X, Y)

    Y_cuped = Y - theta * (X - X_mean)

    return {
        "theta": theta,
        "Y_cuped": Y_cuped,
        "X_mean": X_mean,
    }


def variance_reduction(Y: np.ndarray, Y_cuped: np.ndarray) -> dict:
    """
    Measure variance before/after CUPED and percentage reduction.
    """
    Y = np.asarray(Y)
    Y_cuped = np.asarray(Y_cuped)

    var_before = np.var(Y, ddof=1)
    var_after = np.var(Y_cuped, ddof=1)
    pct_reduction = (1 - var_after / var_before) * 100

    return {
        "var_before": var_before,
        "var_after": var_after,
        "pct_reduction": pct_reduction,
    }


def sample_size_reduction(pct_variance_reduction: float) -> float:
    """
    Required sample size scales linearly with variance (for fixed power/MDE/alpha).
    So % reduction in required sample size == % reduction in variance.
    """
    return pct_variance_reduction
