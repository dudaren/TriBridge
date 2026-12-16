"""Truth-free tolerance for the sensitivity sets: the smallest feasible moment
residual plus the 95th percentile of a block-Rademacher perturbation bound
||delta r|| + B ||delta T|| over communities, with learned features fixed."""
import inspect
import numpy as np
from tribridge import models
_src = inspect.getsource(models.sensitivity_set).replace("def sensitivity_set(", "def sensitivity_set_eps(", 1)
assert _src.count("eps = eps_mult * baseline_residual + 1e-8") == 1
_src = _src.replace("eps = eps_mult * baseline_residual + 1e-8", "eps = eps_mult")
_ns = dict(vars(models)); exec(_src, _ns)
sensitivity_set_eps = _ns["sensitivity_set_eps"]


def block_bound(W, y, Z, comm, B=25.0, alpha=0.05):
    n = len(y); T = Z.T @ W / n; r = Z.T @ y / n
    labels = np.unique(comm); dr, dT = [], []
    for c in labels:
        m = comm == c
        dr.append((Z[m].T @ y[m] - m.sum() * r) / n); dT.append((Z[m].T @ W[m] - m.sum() * T) / n)
    dr, dT = np.asarray(dr), np.asarray(dT); k = len(labels)
    signs = (2 * ((np.arange(2 ** k)[:, None] >> np.arange(k)) & 1) - 1) if k <= 10 else \
        np.random.default_rng(271828).choice([-1, 1], size=(999, k))
    vals = [float(np.linalg.norm(s @ dr) + B * np.linalg.norm(np.einsum("c,cij->ij", s, dT), 2)) for s in signs]
    samp = float(np.quantile(vals, 1 - alpha, method="higher"))
    beta = np.linalg.lstsq(T, r, rcond=None)[0]
    if np.linalg.norm(beta) > B:
        gram, rhs, eye = T.T @ T, T.T @ r, np.eye(T.shape[1]); lo, hi = 0.0, 1.0
        while np.linalg.norm(np.linalg.solve(gram + hi * eye, rhs)) > B: hi *= 10
        for _ in range(80):
            mid = (lo + hi) / 2
            if np.linalg.norm(np.linalg.solve(gram + mid * eye, rhs)) > B: lo = mid
            else: hi = mid
        beta = np.linalg.solve(gram + hi * eye, rhs)
    feas = float(np.linalg.norm(T @ beta - r))
    return {"sampling": samp, "feasibility": feas, "epsilon": feas + samp + 1e-8, "communities": int(k)}
