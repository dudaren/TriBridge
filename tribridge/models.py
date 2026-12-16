"""Neural components: mean-aggregation graph encoders, channel bridges,
minimax critics, and frozen-feature linear duals with row-space diagnostics.

The implementation follows Appendix C of the draft: nonlinear encoders and
bridges are trained by minimax residual moments, then duals, the strength
gate, and weak-channel sensitivity sets operate on frozen penultimate
features via regularized least squares.
"""

import numpy as np
import torch
import torch.nn as nn

CHANNELS = ("direct", "spillover", "peer")
CH_KEY = {"direct": "D", "spillover": "S", "peer": "P"}


def mlp(d_in, d_hidden, d_out, layers=2):
    mods, d = [], d_in
    for _ in range(layers - 1):
        mods += [nn.Linear(d, d_hidden), nn.LayerNorm(d_hidden), nn.GELU()]
        d = d_hidden
    mods.append(nn.Linear(d, d_out))
    return nn.Sequential(*mods)


class MeanSage(nn.Module):
    """One GraphSAGE mean-aggregation layer (encoder radius 1)."""

    def __init__(self, d_in, d_out):
        super().__init__()
        self.lin_self = nn.Linear(d_in, d_out)
        self.lin_nbr = nn.Linear(d_in, d_out)
        self.norm = nn.LayerNorm(d_out)

    def forward(self, x, edge_index, n):
        src, dst = edge_index
        agg = torch.zeros(n, x.shape[1], device=x.device)
        agg.index_add_(0, dst, x[src])
        deg = torch.zeros(n, device=x.device)
        deg.index_add_(0, dst, torch.ones_like(dst, dtype=torch.float32))
        deg = deg.clamp(min=1.0).unsqueeze(1)
        return torch.nn.functional.gelu(self.norm(self.lin_self(x) + self.lin_nbr(agg / deg)))


class AttnSage(nn.Module):
    """Attention-weighted neighbor aggregation.

    Faithful to the differentiated-networked-effect mechanism of Lin et
    al. (KDD 2026): neighbors contribute to interference with learned,
    unequal importance, and the aggregate is rescaled by neighborhood
    size rather than averaged away. Used for the adapted 2026 comparator.
    """

    def __init__(self, d_in, d_out):
        super().__init__()
        self.lin_self = nn.Linear(d_in, d_out)
        self.lin_nbr = nn.Linear(d_in, d_out)
        self.att = nn.Linear(2 * d_out, 1)
        self.scale = nn.Linear(1, d_out)
        self.norm = nn.LayerNorm(d_out)

    def forward(self, x, edge_index, n):
        src, dst = edge_index
        hs = self.lin_self(x)
        hn = self.lin_nbr(x)
        e = torch.nn.functional.leaky_relu(
            self.att(torch.cat([hs[dst], hn[src]], dim=1)).squeeze(-1), 0.2)
        e = e - e.max()
        w = torch.exp(e)
        denom = torch.zeros(n, device=x.device)
        denom.index_add_(0, dst, w)
        denom = denom.clamp(min=1e-8)
        agg = torch.zeros(n, hn.shape[1], device=x.device)
        agg.index_add_(0, dst, hn[src] * (w / denom[dst]).unsqueeze(1))
        deg = torch.zeros(n, device=x.device)
        deg.index_add_(0, dst, torch.ones_like(dst, dtype=torch.float32))
        amp = self.scale(torch.log1p(deg).unsqueeze(1))
        return torch.nn.functional.gelu(self.norm(hs + agg + amp))


class ChannelBridge(nn.Module):
    """h_k = shared trunk + local head, plus nuisance baseline b_k."""

    def __init__(self, d_sh, d_loc, d_ctx, d_hidden=32):
        super().__init__()
        # bridge inputs: encoder features + (A,S,P) + context
        self.h_shared = mlp(d_sh + 3 + d_ctx, d_hidden, 1, layers=2)
        self.h_local = mlp(d_loc + 3 + d_ctx, d_hidden, 1, layers=2)
        self.baseline = mlp(2 + d_ctx, d_hidden, 1, layers=2)  # (D_-k, C)

    def h(self, e_sh, e_loc, d_full, ctx):
        z1 = torch.cat([e_sh, d_full, ctx], dim=1)
        z2 = torch.cat([e_loc, d_full, ctx], dim=1)
        return self.h_shared(z1).squeeze(-1) + self.h_local(z2).squeeze(-1)

    def b(self, d_minus, ctx):
        return self.baseline(torch.cat([d_minus, ctx], dim=1)).squeeze(-1)


class Critic(nn.Module):
    def __init__(self, d_in, d_hidden=32):
        super().__init__()
        self.net = mlp(d_in, d_hidden, 1, layers=2)

    def forward(self, v):
        return self.net(v).squeeze(-1)


def train_channel_bridge(bridge, critic, feats, steps=300, lr=1e-3,
                         critic_lr=5e-4, lam_f=1.0, critic_steps=2, wd=1e-4):
    """Minimax residualized conditional-moment training for one channel.

    feats: dict with e_sh, e_loc, d_full, d_minus, ctx, v (critic input), y
    Objective (paper eq. 23): E[f(V)(Y - h - b)] - lam_f/2 E[f^2] + reg.
    """
    opt_h = torch.optim.AdamW(
        list(bridge.parameters()), lr=lr, weight_decay=wd)
    opt_f = torch.optim.AdamW(critic.parameters(), lr=critic_lr, weight_decay=wd)
    y = feats["y"]
    for _ in range(steps):
        for _ in range(critic_steps):
            resid = y - bridge.h(feats["e_sh"], feats["e_loc"], feats["d_full"], feats["ctx"]) \
                      - bridge.b(feats["d_minus"], feats["ctx"])
            f = critic(feats["v"])
            loss_f = -(f * resid.detach()).mean() + 0.5 * lam_f * (f ** 2).mean()
            opt_f.zero_grad(); loss_f.backward(); opt_f.step()
        resid = y - bridge.h(feats["e_sh"], feats["e_loc"], feats["d_full"], feats["ctx"]) \
                  - bridge.b(feats["d_minus"], feats["ctx"])
        f = critic(feats["v"]).detach()
        loss_h = (f * resid).mean()
        opt_h.zero_grad(); loss_h.backward()
        torch.nn.utils.clip_grad_norm_(bridge.parameters(), 5.0)
        opt_h.step()
    with torch.no_grad():
        resid = y - bridge.h(feats["e_sh"], feats["e_loc"], feats["d_full"], feats["ctx"]) \
                  - bridge.b(feats["d_minus"], feats["ctx"])
        f = critic(feats["v"])
        moment = float((f * resid).mean().abs() / (f.std() + 1e-8))
    return moment


# ---------------------------------------------------------------------------
# Frozen-feature linear algebra: duals, gate diagnostics, sensitivity sets
# ---------------------------------------------------------------------------

def poly_basis(x):
    """[1, x, x^2 pairwise-lite] basis, standardized. x: [n, d] numpy."""
    x = (x - x.mean(0)) / (x.std(0) + 1e-8)
    cols = [np.ones(len(x))] + [x[:, j] for j in range(x.shape[1])]
    cols += [x[:, j] ** 2 for j in range(x.shape[1])]
    return np.column_stack(cols)


def residualize(F, Bmat, ridge=1e-4):
    """Residualize columns of F against span(Bmat) via ridge projection."""
    G = Bmat.T @ Bmat / len(Bmat) + ridge * np.eye(Bmat.shape[1])
    coef = np.linalg.solve(G, Bmat.T @ F / len(Bmat))
    return F - Bmat @ coef


def dual_diagnostics(Phi_W, Phi_Z, a_vec, B_nuis, tau_grid=(2.0,), ridge=1e-3):
    """Row-space residual and minimum-feasible dual norm on frozen features.

    Phi_W: bridge-side features [n, p] (residualized against nuisance basis)
    Phi_Z: critic-side features [n, r] (residualized, whitened)
    a_vec: empirical contrast row [p]
    Returns (delta, lam, q_weights, T_hat)
    """
    Phi_W = residualize(Phi_W, B_nuis)
    Phi_Z = residualize(Phi_Z, B_nuis)
    # whiten critic features
    U, s, Vt = np.linalg.svd(Phi_Z, full_matrices=False)
    keep = s > 1e-6 * s.max()
    Phi_Zw = U[:, keep]
    T_hat = Phi_Zw.T @ Phi_W / len(Phi_W)          # [r', p]
    # scale so contrast row and operator are comparable
    scale = np.linalg.norm(a_vec) + 1e-12
    q, res, *_ = np.linalg.lstsq(T_hat.T, a_vec, rcond=None)
    delta = float(np.linalg.norm(T_hat.T @ q - a_vec) / scale)
    # minimum-norm solution within tolerance tau * delta_min via ridge path
    lam_norm = float(np.linalg.norm(q))
    return delta, lam_norm, q, T_hat, Phi_Zw


def _start_stream(curated, fallback, have_candidates):
    """Yield curated dual starts, then the fallback grid only if nothing
    has certified a bound yet."""
    for s in curated:
        yield s
    if not have_candidates():
        for s in fallback:
            yield s

def sensitivity_set(Phi_W, y_res, a_vec, T_hat, Phi_Zw, eps_mult=1.5,
                    B_cap=25.0, return_diagnostics=False):
    """Sieve sensitivity bounds: min/max a^T beta s.t. ||A beta - r|| <= eps,
    ||beta|| <= B.  A = T_hat (moment operator on whitened critic feats),
    r = empirical residual moments.  SLSQP supplies primal endpoints from a
    norm-constrained least-squares feasible point.  A separately optimized
    Lagrange dual supplies a lower bound for each signed minimization; small
    primal--dual gap plus KKT residuals certify numerical endpoint accuracy.
    """
    from scipy.optimize import least_squares, minimize, nnls

    r_vec = Phi_Zw.T @ y_res / len(y_res)
    # Minimum-moment-residual point under the bridge-radius constraint.
    # A ridge path solves the norm-constrained least-squares problem.
    p = Phi_W.shape[1]
    gram = T_hat.T @ T_hat
    rhs = T_hat.T @ r_vec
    beta_ls = np.linalg.lstsq(T_hat, r_vec, rcond=None)[0]
    if np.linalg.norm(beta_ls) <= B_cap:
        beta0 = beta_ls
    else:
        lo_lam, hi_lam = 0.0, 1.0
        eye = np.eye(p)
        while np.linalg.norm(np.linalg.solve(
                gram + hi_lam * eye, rhs)) > B_cap:
            hi_lam *= 10.0
        for _ in range(80):
            mid = 0.5 * (lo_lam + hi_lam)
            beta_mid = np.linalg.solve(gram + mid * eye, rhs)
            if np.linalg.norm(beta_mid) > B_cap:
                lo_lam = mid
            else:
                hi_lam = mid
        beta0 = np.linalg.solve(gram + hi_lam * eye, rhs)
    baseline_residual = float(np.linalg.norm(T_hat @ beta0 - r_vec))
    eps = eps_mult * baseline_residual + 1e-8

    # Scale both inequalities to order one.  The unscaled squared moment
    # constraint can be around 1e-16 and is then effectively invisible to
    # SLSQP's absolute stopping tests.
    eps_sq = eps ** 2
    cap_sq = B_cap ** 2

    def moment_slack(beta):
        v = T_hat @ beta - r_vec
        return 1.0 - float(v @ v) / eps_sq

    def moment_jac(beta):
        return -2.0 * T_hat.T @ (T_hat @ beta - r_vec) / eps_sq

    def norm_slack(beta):
        return 1.0 - float(beta @ beta) / cap_sq

    def norm_jac(beta):
        return -2.0 * beta / cap_sq

    constraints = (
        {"type": "ineq", "fun": moment_slack, "jac": moment_jac},
        {"type": "ineq", "fun": norm_slack, "jac": norm_jac},
    )

    r_sq = float(r_vec @ r_vec)
    U_A, s_A_all, Vt_A = np.linalg.svd(T_hat, full_matrices=True)
    if len(s_A_all):
        rank_A = int(np.sum(s_A_all > 1e-12 * s_A_all.max()))
    else:
        rank_A = 0
    s_A = s_A_all[:rank_A]
    r_A = U_A[:, :rank_A].T @ r_vec

    def dual_certificate(direction, beta):
        """Optimize the two-variable squared-constraint Lagrange dual.

        For signed objective c^T beta, lambda, mu >= 0 give the global lower
        bound
          lambda(r'r-eps^2)-mu B^2 - 1/4 q'Q^{-1}q,
        Q=lambda A'A+mu I and q=c-2 lambda A'r.
        Positive log-parameters keep Q nonsingular while allowing either
        multiplier to approach zero.
        """
        c = direction * a_vec
        c_A = Vt_A @ c
        primal_bound = float(c @ beta)
        residual = T_hat @ beta - r_vec
        kkt_cols = np.column_stack(
            [2.0 * T_hat.T @ residual, 2.0 * beta])
        multipliers_kkt, _ = nnls(kkt_cols, -c)
        multipliers0 = np.maximum(multipliers_kkt, 1e-12)

        def evaluate(log_mult, with_grad=True):
            lam, mu = np.exp(log_mult)
            # Work in A's singular-vector basis.  Directly solving
            # (lambda A'A + mu I) can lose the 1e-8-scale moment boundary
            # when lambda/mu is large; the diagonal representation avoids
            # that cancellation and exposes the null space exactly.
            q_A = c_A.copy()
            denom = np.full(p, mu)
            if rank_A:
                q_A[:rank_A] -= 2.0 * lam * s_A * r_A
                denom[:rank_A] += lam * s_A ** 2
            qsolve_A = q_A / denom
            beta_dual = -0.5 * (Vt_A.T @ qsolve_A)
            dual_value = (
                lam * (r_sq - eps_sq) - mu * cap_sq
                - 0.25 * float(np.sum(q_A * qsolve_A))
            )
            if not with_grad:
                return dual_value, beta_dual
            f_moment = float(
                (T_hat @ beta_dual - r_vec)
                @ (T_hat @ beta_dual - r_vec) - eps_sq)
            f_norm = float(beta_dual @ beta_dual - cap_sq)
            # Envelope theorem, followed by the log-parameter chain rule.
            grad = -np.array([lam * f_moment, mu * f_norm])
            return -dual_value, grad

        curated = [
            np.log(multipliers0),
            np.zeros(2),
            np.array([8.0, -4.0]),
            np.array([-4.0, 8.0]),
        ]
        # A coarse deterministic grid is held in reserve. Near-degenerate
        # problems (an almost unconstrained coordinate under a missing
        # block) can leave every curated start on the wrong side of weak
        # duality in finite precision, and any one valid candidate anywhere
        # in the box certifies the bound. The grid runs only when the
        # curated starts all fail, so the common case stays cheap.
        fallback = [np.array([a, b], dtype=float)
                    for a in (-20.0, -12.0, -4.0, 4.0, 12.0, 20.0)
                    for b in (-20.0, -12.0, -4.0, 4.0, 12.0, 20.0)]
        candidates = []
        for start in _start_stream(curated, fallback, lambda: candidates):
            result_dual = minimize(
                fun=lambda x: evaluate(x)[0],
                x0=start,
                jac=lambda x: evaluate(x)[1],
                bounds=[(-25.0, 25.0), (-25.0, 25.0)],
                method="L-BFGS-B",
                options={"ftol": 1e-14, "gtol": 1e-10, "maxiter": 1000},
            )
            dual_value, beta_dual = evaluate(result_dual.x, with_grad=False)
            # In finite precision an extremely ill-conditioned Q can produce
            # a value that violates weak duality.  Such a numerical candidate
            # is not a certificate and is discarded.
            weak_duality_tol = 1e-7 * (1.0 + abs(primal_bound))
            if (np.isfinite(dual_value)
                    and dual_value <= primal_bound + weak_duality_tol):
                candidates.append((dual_value, result_dual, beta_dual))
            # When both curved constraints bind, solve their two KKT
            # equalities directly in the two log multipliers.  This removes
            # the small boundary drift that a generic quasi-Newton stopping
            # rule can leave when epsilon is near machine precision.
            def active_residual(log_mult):
                _, beta_active = evaluate(log_mult, with_grad=False)
                return np.array([
                    (np.linalg.norm(T_hat @ beta_active - r_vec) - eps)
                    / max(eps, 1e-12),
                    (np.linalg.norm(beta_active) - B_cap) / B_cap,
                ])

            refined = least_squares(
                active_residual, result_dual.x,
                bounds=(-25.0 * np.ones(2), 25.0 * np.ones(2)),
                xtol=1e-14, ftol=1e-14, gtol=1e-14, max_nfev=1000,
            )
            dual_refined, beta_refined = evaluate(
                refined.x, with_grad=False)
            if (np.isfinite(dual_refined)
                    and dual_refined <= primal_bound + weak_duality_tol):
                # Give the refinement the fields used below.
                refined.nit = int(refined.nfev)
                candidates.append((dual_refined, refined, beta_refined))
        if not candidates:
            raise RuntimeError(
                "Sensitivity-set dual solver produced no valid lower bound")
        dual_value, result_dual, beta_dual = max(
            candidates, key=lambda item: item[0])
        lam_dual, mu_dual = np.exp(result_dual.x)

        primal_value = float(c @ beta)
        dual_gap = primal_value - dual_value
        gap_scale = 1.0 + abs(primal_value)
        def kkt_metrics(lam, mu):
            stationarity = (
                c + 2.0 * lam * T_hat.T @ residual + 2.0 * mu * beta)
            stationarity_rel = float(
                np.linalg.norm(stationarity)
                / (1.0 + np.linalg.norm(c)))
            moment_comp = float(
                abs(lam * (float(residual @ residual) - eps_sq))
                / gap_scale)
            norm_comp = float(
                abs(mu * (float(beta @ beta) - cap_sq)) / gap_scale)
            return stationarity_rel, moment_comp, norm_comp

        metrics_nnls = kkt_metrics(*multipliers_kkt)
        metrics_dual = kkt_metrics(lam_dual, mu_dual)
        if max(metrics_dual) < max(metrics_nnls):
            multiplier_source = "optimized_dual"
            lam_kkt, mu_kkt = lam_dual, mu_dual
            stationarity_rel, moment_comp, norm_comp = metrics_dual
        else:
            multiplier_source = "endpoint_nnls"
            lam_kkt, mu_kkt = multipliers_kkt
            stationarity_rel, moment_comp, norm_comp = metrics_nnls
        certificate = {
            "kkt_lambda_moment": float(lam_kkt),
            "kkt_lambda_norm": float(mu_kkt),
            "kkt_multiplier_source": multiplier_source,
            "dual_lambda_moment": float(lam_dual),
            "dual_lambda_norm": float(mu_dual),
            "dual_value": float(dual_value),
            "primal_value": primal_value,
            "duality_gap": float(dual_gap),
            "relative_duality_gap": float(dual_gap / gap_scale),
            "stationarity_relative": stationarity_rel,
            "moment_complementarity": moment_comp,
            "norm_complementarity": norm_comp,
            "nnls_stationarity_relative": metrics_nnls[0],
            "dual_stationarity_relative": metrics_dual[0],
            "dual_solver_success": bool(result_dual.success),
            "dual_solver_iterations": int(result_dual.nit),
            "dual_recovered_primal_distance": float(
                np.linalg.norm(beta - beta_dual)),
            "dual_recovered_moment_residual": float(
                np.linalg.norm(T_hat @ beta_dual - r_vec)),
            "dual_recovered_bridge_norm": float(np.linalg.norm(beta_dual)),
        }
        return certificate, beta_dual

    def make_feasible(beta):
        """Return the nearest bisection point toward beta0 that is feasible."""
        if (np.linalg.norm(T_hat @ beta - r_vec) <= eps
                and np.linalg.norm(beta) <= B_cap):
            return beta
        left, right = 0.0, 1.0
        for _ in range(80):
            mix = 0.5 * (left + right)
            candidate = (1.0 - mix) * beta + mix * beta0
            feasible = (
                np.linalg.norm(T_hat @ candidate - r_vec) <= eps
                and np.linalg.norm(candidate) <= B_cap)
            if feasible:
                right = mix
            else:
                left = mix
        return (1.0 - right) * beta + right * beta0

    def solve(direction):
        def primal_minimize(start):
            return minimize(
                fun=lambda beta: float(direction * (a_vec @ beta)),
                x0=start,
                jac=lambda beta: direction * a_vec,
                constraints=constraints,
                method="SLSQP",
                options={"ftol": 1e-12, "maxiter": 3000, "disp": False},
            )

        result = primal_minimize(beta0.copy())
        beta = result.x
        # SLSQP may stop a few ulps outside a curved boundary (especially
        # when eps is about 1e-8).  Move minimally toward the known feasible
        # beta0; convexity guarantees the segment eventually becomes
        # feasible, and the duality-gap check below rejects material loss.
        beta = make_feasible(beta)
        cert, beta_dual = dual_certificate(direction, beta)
        # A dual-recovered point is often a much sharper warm start when the
        # moment tube is extremely thin.  Re-polish it with the primal
        # constraints instead of projecting it along a potentially long
        # segment toward beta0.
        result_polished = primal_minimize(beta_dual)
        beta_polished = make_feasible(result_polished.x)
        if float(direction * (a_vec @ beta_polished)) \
                < float(direction * (a_vec @ beta)):
            result = result_polished
            beta = beta_polished
            cert, beta_dual = dual_certificate(direction, beta)
        # The independently optimized dual also recovers its Lagrangian
        # minimizer.  When that produces a better feasible primal point, use
        # it and recompute the KKT diagnostics at the selected endpoint.
        beta_dual = make_feasible(beta_dual)
        if float(direction * (a_vec @ beta_dual)) \
                < float(direction * (a_vec @ beta)):
            beta = beta_dual
            cert, _ = dual_certificate(direction, beta)
        moment_residual = float(np.linalg.norm(T_hat @ beta - r_vec))
        bridge_norm = float(np.linalg.norm(beta))
        moment_tol = max(1e-12, 1e-6 * eps)
        norm_tol = max(1e-10, 1e-7 * B_cap)
        if (moment_residual > eps + moment_tol
                or bridge_norm > B_cap + norm_tol):
            raise RuntimeError(
                "Sensitivity-set solver failed verification: "
                f"success={result.success}, status={result.status}, "
                f"moment={moment_residual:.6g}>{eps:.6g}, "
                f"norm={bridge_norm:.6g}>{B_cap:.6g}, "
                f"message={result.message}"
            )
        if (cert["relative_duality_gap"] < -1e-7
                or cert["relative_duality_gap"] > 5e-3
                or cert["stationarity_relative"] > 1e-2
                or cert["moment_complementarity"] > 1e-2
                or cert["norm_complementarity"] > 1e-2):
            raise RuntimeError(
                "Sensitivity-set endpoint failed primal-dual verification: "
                f"gap={cert['relative_duality_gap']:.3g}, "
                f"stationarity={cert['stationarity_relative']:.3g}, "
                f"moment_comp={cert['moment_complementarity']:.3g}, "
                f"norm_comp={cert['norm_complementarity']:.3g}"
            )
        return float(a_vec @ beta), beta, result, cert

    lo, beta_lower, result_lower, cert_lower = solve(+1.0)
    hi, beta_upper, result_upper, cert_upper = solve(-1.0)
    if lo > hi:
        raise RuntimeError(f"Sensitivity bounds inverted: lower={lo}, upper={hi}")
    if not return_diagnostics:
        return lo, hi
    diagnostics = {
        "epsilon": float(eps),
        "bridge_radius": float(B_cap),
        "baseline_moment_residual": baseline_residual,
        "lower_moment_residual": float(
            np.linalg.norm(T_hat @ beta_lower - r_vec)),
        "upper_moment_residual": float(
            np.linalg.norm(T_hat @ beta_upper - r_vec)),
        "lower_bridge_norm": float(np.linalg.norm(beta_lower)),
        "upper_bridge_norm": float(np.linalg.norm(beta_upper)),
        "lower_solver_iterations": int(result_lower.nit),
        "upper_solver_iterations": int(result_upper.nit),
        "lower_primal_solver_success": bool(result_lower.success),
        "upper_primal_solver_success": bool(result_upper.success),
        "lower_primal_solver_status": int(result_lower.status),
        "upper_primal_solver_status": int(result_upper.status),
        "lower_certificate": cert_lower,
        "upper_certificate": cert_upper,
        "solver": "SLSQP_primal_plus_Lagrange_dual",
        "solver_verified": True,
        "certificate_tolerances": {
            "relative_duality_gap": 5e-3,
            "stationarity_relative": 1e-2,
            "complementarity": 1e-2,
        },
    }
    return lo, hi, diagnostics


def network_hac_variance(scores, edge_index, n, bandwidth=2):
    """Bartlett-kernel network HAC variance of mean(scores) via BFS shells."""
    import collections
    adj = collections.defaultdict(list)
    src, dst = edge_index
    for a, b in zip(src.tolist(), dst.tolist()):
        adj[a].append(b)
    phi = scores - scores.mean()
    total = float((phi ** 2).sum())
    # shell accumulation via per-node BFS (sparse graphs: cheap)
    contrib = np.zeros(bandwidth + 1)
    contrib[0] = total
    for i in range(n):
        seen = {i}
        frontier = [i]
        for h in range(1, bandwidth + 1):
            nxt = set()
            for u in frontier:
                for v in adj[u]:
                    if v not in seen:
                        nxt.add(v)
            seen |= nxt
            frontier = list(nxt)
            w = 1.0 - h / (bandwidth + 1)
            contrib[h] += w * phi[i] * sum(phi[j] for j in frontier)
    var = contrib.sum() / (n ** 2)
    return max(var, 1e-12), contrib.tolist()
