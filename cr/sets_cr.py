"""Sensitivity-set endpoints from stored fold systems.

min / max a^T beta  subject to  ||T beta - r|| <= eps,  ||beta|| <= B.

The program is solved through its two-multiplier Lagrange dual in the singular
basis of T by nested bisection. Every endpoint is returned with its primal
point, the constraint residuals and the duality gap.

Tolerance rule (no effect truth is used): eps is the smallest moment residual
feasible inside the ball plus the 95th percentile of ||sum_g xi_g S_g|| / n over
Rademacher signs xi, where S_g are the community sums of the ridge-residual
moments. All sign vectors are enumerated up to twelve communities and 999 are
drawn otherwise.
"""
import numpy as np

B_CAP = 25.0


def _svd(T, r):
    U, s, Vt = np.linalg.svd(T, full_matrices=True)
    m, p = T.shape
    sig = np.zeros(p); sig[:len(s)] = s
    rho_all = U.T @ r
    rho = np.zeros(p); k = min(m, p); rho[:k] = rho_all[:k]
    tail = float(np.sum(rho_all[k:] ** 2))
    return sig, rho, tail, Vt


def min_residual(T, r, B=B_CAP):
    sig, rho, tail, _ = _svd(T, r)
    def b(mu):
        return sig * rho / (sig ** 2 + mu)
    nz = sig > 1e-12 * max(sig.max(), 1e-300)
    b0 = np.zeros_like(rho); b0[nz] = rho[nz] / sig[nz]
    if np.linalg.norm(b0) <= B:
        x = b0
    else:
        lo, hi = -80.0, 80.0
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if np.linalg.norm(b(np.exp(mid))) > B: lo = mid
            else: hi = mid
        x = b(np.exp(hi))
    return float(np.sqrt(np.sum((sig * x - rho) ** 2) + tail))


def solve_min(c_v, sig, rho, tail, eps, B):
    """min c^T b. Returns primal value, dual value, residual, norm, b."""
    eps2 = eps ** 2 - tail

    def prim(lam):
        num = 2 * lam * sig * rho - c_v
        den_s = 2 * lam * sig ** 2
        def bm(mu): return num / (den_s + 2 * mu)
        lo, hi = -90.0, 60.0
        if np.linalg.norm(bm(np.exp(lo))) <= B:
            return bm(np.exp(lo)), np.exp(lo)
        for _ in range(120):
            mid = 0.5 * (lo + hi)
            if np.linalg.norm(bm(np.exp(mid))) > B: lo = mid
            else: hi = mid
        return bm(np.exp(hi)), np.exp(hi)
    def res2(b): return float(np.sum((sig * b - rho) ** 2))
    nc = np.linalg.norm(c_v)
    b = -c_v * B / (nc + 1e-300)
    if res2(b) <= eps2:
        lam, mu = 0.0, nc / (2 * B)
    else:
        lo, hi = -60.0, 80.0
        for _ in range(140):
            mid = 0.5 * (lo + hi)
            bb, _ = prim(np.exp(mid))
            if res2(bb) > eps2: lo = mid
            else: hi = mid
        lam = np.exp(hi); b, mu = prim(lam)
    q = c_v - 2 * lam * sig * rho
    den = lam * sig ** 2 + mu
    dual = lam * (np.sum(rho ** 2) - eps2) - mu * B ** 2 - 0.25 * float(np.sum(q ** 2 / np.maximum(den, 1e-300)))
    return float(c_v @ b), float(dual), float(np.sqrt(res2(b) + tail)), float(np.linalg.norm(b)), b


def endpoints(T, r, a, eps, B=B_CAP):
    sig, rho, tail, Vt = _svd(T, r)
    c = Vt @ a
    lo = solve_min(c, sig, rho, tail, eps, B)
    hi = solve_min(-c, sig, rho, tail, eps, B)
    cert = {"gap_lo": (lo[0] - lo[1]) / (1 + abs(lo[0])), "gap_hi": (hi[0] - hi[1]) / (1 + abs(hi[0])),
            "res_lo": lo[2], "res_hi": hi[2], "norm_lo": lo[3], "norm_hi": hi[3], "eps": eps}
    return lo[0], -hi[0], cert


def rademacher_q(Sg, n, sizes=None, alpha=0.05, draws=999):
    G = Sg.shape[0]
    if sizes is not None:
        Sg = Sg - (sizes / sizes.sum())[:, None] * Sg.sum(0)
    if G <= 12:
        signs = 2.0 * ((np.arange(2 ** G)[:, None] >> np.arange(G)) & 1) - 1
    else:
        signs = np.random.default_rng(271828).choice([-1.0, 1.0], size=(draws, G))
    v = np.linalg.norm(signs @ Sg, axis=1) / n
    return float(np.quantile(v, 1 - alpha, method="higher"))


def run_set(npz, key, rule="rademacher", contrast="a_ev", mult=None, B=B_CAP, joint=False):
    """Fold-weighted projection. key is the channel name (or None for joint)."""
    lo = hi = 0.0; folds = []
    f = 0
    while True:
        pre = f"sys_{f}_" if joint else f"sys_{key}_{f}_"
        if pre + "T" not in npz.files: break
        T, r, Sg, meta = npz[pre + "T"], npz[pre + "r"], npz[pre + "Sg"], npz[pre + "meta"]
        a = npz[pre + f"a_{key}"] if joint else npz[pre + contrast]
        rmin = min_residual(T, r, B)
        eps = (rmin + rademacher_q(Sg, meta[0])) if rule == "rademacher" else (mult * rmin + 1e-8)
        l, h, cert = endpoints(T, r, a, eps, B)
        lo += meta[3] * l; hi += meta[3] * h
        folds.append({"lower": l, "upper": h, "rmin": rmin, **cert}); f += 1
    return lo, hi, folds
