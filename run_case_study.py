"""Clustered regression helpers used in cr/case_benchmarks.py for Section 8."""

import numpy as np


def _cluster_cov(X, resid, cluster, XtX_inv):
    meat = np.zeros((X.shape[1], X.shape[1]))
    for c in np.unique(cluster):
        m = cluster == c
        u = X[m].T @ resid[m]
        meat += np.outer(u, u)
    return XtX_inv @ meat @ XtX_inv


def cluster_ols(y, X, cluster, add_const=True):
    if add_const:
        X = np.column_stack([np.ones(len(y)), X])
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    V = _cluster_cov(X, y - X @ beta, cluster, XtX_inv)
    return beta, np.sqrt(np.maximum(np.diag(V), 0))


def cluster_2sls(y, D, Zinst, W, cluster):
    """One endogenous regressor D, one instrument Zinst, exogenous W."""
    ones = np.ones((len(y), 1))
    X1 = np.column_stack([ones, Zinst, W])          # first stage
    XtX_inv = np.linalg.pinv(X1.T @ X1)
    g = XtX_inv @ (X1.T @ D)
    Dhat = X1 @ g
    V1 = _cluster_cov(X1, D - Dhat, cluster, XtX_inv)
    F = (g[1] / max(np.sqrt(max(V1[1, 1], 0)), 1e-12)) ** 2

    X2 = np.column_stack([ones, Dhat, W])           # second stage
    X2tX2_inv = np.linalg.pinv(X2.T @ X2)
    beta = X2tX2_inv @ (X2.T @ y)
    Xact = np.column_stack([ones, D, W])
    V2 = _cluster_cov(X2, y - Xact @ beta, cluster, X2tX2_inv)
    return beta[1], float(np.sqrt(max(V2[1, 1], 0))), float(F), float(g[1])


def demean_by(v, group):
    out = np.asarray(v, float).copy()
    for g in np.unique(group):
        m = group == g
        out[m] -= out[m].mean()
    return out
