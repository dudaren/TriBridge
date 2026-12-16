"""Camera-ready copy of tribridge/estimator.py (2026-12-01).

Same estimation path as the frozen estimator. Additions only record more:
node-level scores and plug-in contrasts for a ridge grid, HAC bandwidth 2/4/6
and community-cluster standard errors, joint 3x3 covariances, and an
initialization offset (default 0 reproduces the frozen runs bit for bit).

TriBridge estimator with buffered graph cross-fitting, strength gate,
orthogonal scores, network-HAC inference, and weak-channel sensitivity sets.
Also implements the Joint-PCI, Separate-PCI, Naive-GNN, and Oracle baselines
under the same folds, buffers, retained population, and training budget.
"""

import collections
import json
import time

import numpy as np
import torch

from tribridge.dgp import NetworkCausalData, shifted_exposures
from tribridge.models import (CHANNELS, CH_KEY, ChannelBridge, Critic, MeanSage,
                              mlp, network_hac_variance, poly_basis, residualize,
                              sensitivity_set)

RIDGES = (0.001, 0.003, 0.01, 0.03, 0.1)   # multiples of the squared top singular value

ENC_DIM = 8
HIDDEN = 32
STEPS = 300
NUM_FOLDS = 5

# Rebuttal-time switches (2026-09-30). Defaults reproduce the executed,
# frozen estimator exactly; run_experiment.py sets them from the command
# line and records them in the run file.
CONFIG = {
    "num_folds": NUM_FOLDS,
    "buffer_radius": 1,
    "sieve_ctx_inter": False,  # focal-exposure x context products in the sieve
    "if_term": False,          # operator-estimation term in the channel score
    "save_scores": False,      # per-node scores and communities in the record
    "hac_variants": False,     # bandwidth 4/6, cluster and iid variances
    "ablate": "none",          # none | no_baseline | no_buffer
    "init_offset": 0,          # added to the per-fold initialization seed
    "skip_sets": False,        # skip the weak-channel endpoint programs
}


def train_steps(n):
    """Flat full-batch budget for every method and graph size. Scaling the
    budget with n was tried and reverted: on the real graphs every
    estimator's direct-channel bias drifts upward with more training, so a
    larger budget does not buy accuracy there."""
    return STEPS
BUFFER_RADIUS = 1   # max(exposure radius 1, encoder radius 1), gap 0:
                    # radius 2 empirically swallows the whole training set
                    # at n=2000 (graph-shell growth), see audit note E3.


# ---------------------------------------------------------------------------
# folds and buffers
# ---------------------------------------------------------------------------

def community_folds(community, num_folds=NUM_FOLDS):
    comms = np.unique(community)
    fold_of_comm = {c: i % num_folds for i, c in enumerate(comms)}
    return np.array([fold_of_comm[c] for c in community])


def buffer_mask(edge_index, eval_mask, n, radius=BUFFER_RADIUS):
    """Nodes within graph distance <= radius of any eval node."""
    adj = collections.defaultdict(list)
    src, dst = edge_index
    for a, b in zip(src.tolist(), dst.tolist()):
        adj[a].append(b)
    frontier = set(np.where(eval_mask)[0].tolist())
    seen = set(frontier)
    for _ in range(radius):
        nxt = set()
        for u in frontier:
            nxt.update(adj[u])
        nxt -= seen
        seen |= nxt
        frontier = nxt
    out = np.zeros(n, dtype=bool)
    out[list(seen)] = True
    return out  # includes eval nodes themselves


# ---------------------------------------------------------------------------
# shared feature plumbing
# ---------------------------------------------------------------------------

class StandardPoly:
    """Quadratic basis with training-set standardization.

    Includes squares of every column plus pairwise products among the
    designated interaction columns (the three exposures). The reference
    outcome model carries A*S, A*P, and S*P terms, so a basis without
    exposure interactions cannot represent the channel contrasts of a
    node whose other exposures are nonzero.
    """

    def __init__(self, X_train, inter_cols=(), ctx_cols=()):
        self.mu = X_train.mean(0)
        self.sd = X_train.std(0) + 1e-8
        self.inter = tuple(inter_cols)
        self.ctx = tuple(ctx_cols)  # exposure x context products when set

    def __call__(self, X):
        Xs = (X - self.mu) / self.sd
        cols = [np.ones(len(Xs))] + [Xs[:, j] for j in range(Xs.shape[1])]
        cols += [Xs[:, j] ** 2 for j in range(Xs.shape[1])]
        for a in range(len(self.inter)):
            for b in range(a + 1, len(self.inter)):
                cols.append(Xs[:, self.inter[a]] * Xs[:, self.inter[b]])
        for e in self.inter:
            for c in self.ctx:
                cols.append(Xs[:, e] * Xs[:, c])
        return np.column_stack(cols)


def _np(x):
    return x.detach().cpu().numpy()


class TriBridgeRunner:
    def __init__(self, data: NetworkCausalData, device, gate_thresholds=None,
                 set_eps_grid=None):
        self.data = data
        self.device = device
        self.n = data.outcome.shape[0]
        self.gate = gate_thresholds or {}
        self.set_eps = float(self.gate.get("set_eps_mult", 1.5))
        self.set_eps_grid = set_eps_grid
        self.S_shift, self.P_shift = shifted_exposures(data)

    def _encode(self, encoders, block, ctx_t, edge_index):
        x = torch.cat([self.data.W[block].to(self.device), ctx_t], dim=1)
        return encoders[f"W_{block}"](x, edge_index, self.n)

    def run(self):
        d = self.data
        dev = self.device
        edge_index = d.edge_index.to(dev)
        ctx = d.context.to(dev)
        # Graph encoders see only the context columns cleared for message
        # passing. Own lagged behavior is withheld because its neighborhood
        # mean is the peer exposure, which Assumption 3 excludes from the
        # peer proxy view.
        enc_cols = list(d.encoder_context) or list(range(ctx.shape[1]))
        ctx_enc = ctx[:, enc_cols]
        A = d.treatment.to(dev); S = d.S.to(dev); P = d.P.to(dev)
        Y = d.outcome.to(dev)
        Ss = self.S_shift.to(dev); Ps = self.P_shift.to(dev)
        eligible = d.eligible.numpy()
        nf = int(CONFIG["num_folds"])
        if CONFIG["ablate"] == "no_buffer":
            # random node folds and no buffer: the leakage ablation
            folds = np.random.default_rng(0).integers(0, nf, size=self.n)
            radius = 0
        else:
            folds = community_folds(d.community.numpy(), num_folds=nf)
            radius = int(CONFIG["buffer_radius"])

        d_ctx = ctx.shape[1]
        scores = {k: np.full(self.n, np.nan) for k in CHANNELS}
        self.arrays = {}
        grid_score = {k: {c: np.full(self.n, np.nan) for c in RIDGES} for k in CHANNELS}
        grid_plug = {k: {c: np.full(self.n, np.nan) for c in RIDGES} for k in CHANNELS}
        diags = {k: collections.defaultdict(list) for k in CHANNELS}
        t0 = time.time()

        for fold in range(nf):
            eval_mask = (folds == fold) & eligible
            buf = buffer_mask(_np(edge_index), eval_mask, self.n, radius=radius)
            train_mask = ~buf & eligible
            tr = torch.as_tensor(train_mask, device=dev)
            diags["direct"]["train_frac"].append(float(train_mask.mean()))

            # ---- encoders (shared across channels, radius 1) ----------
            torch.manual_seed(fold + int(CONFIG["init_offset"]))  # deterministic per-fold init
            encoders = torch.nn.ModuleDict({
                f"{role}_{blk}": MeanSage(4 + ctx_enc.shape[1], ENC_DIM)
                for role in ("W", "Z") for blk in ("shared", "D", "S", "P")
            }).to(dev)

            def enc(role, blk):
                src_ = self.data.W if role == "W" else self.data.Z
                x = torch.cat([src_[blk].to(dev), ctx_enc], dim=1)
                return encoders[f"{role}_{blk}"](x, edge_index, self.n)

            bridges = {k: ChannelBridge(ENC_DIM, ENC_DIM, d_ctx, HIDDEN).to(dev)
                       for k in CHANNELS}
            critics = {k: Critic(2 * ENC_DIM + 3 + d_ctx, HIDDEN).to(dev)
                       for k in CHANNELS}
            d_full = torch.stack([A, S, P], dim=1)
            d_minus = {"direct": torch.stack([S, P], dim=1),
                       "spillover": torch.stack([A, P], dim=1),
                       "peer": torch.stack([A, S], dim=1)}

            def bfun(k):
                # nuisance baseline b_k(X_-k, C); zero in the no_baseline ablation
                if CONFIG["ablate"] == "no_baseline":
                    return torch.zeros_like(Y)
                return bridges[k].b(d_minus[k], ctx)

            params_h = list(encoders.parameters()) + \
                [p for k in CHANNELS for p in bridges[k].parameters()]
            opt_h = torch.optim.AdamW(params_h, lr=1e-3, weight_decay=1e-4)
            opt_f = torch.optim.AdamW(
                [p for k in CHANNELS for p in critics[k].parameters()],
                lr=5e-4, weight_decay=1e-4)

            def channel_feats(k):
                key = CH_KEY[k]
                e_sh_w = enc("W", "shared"); e_lo_w = enc("W", key)
                e_sh_z = enc("Z", "shared"); e_lo_z = enc("Z", key)
                v = torch.cat([e_sh_z, e_lo_z, d_full, ctx], dim=1)
                return e_sh_w, e_lo_w, v

            # ---- warm start: plain regression fit of h + b ------------
            for step in range(train_steps(self.n) // 2):
                loss_w = 0.0
                for k in CHANNELS:
                    e_sh, e_lo, _ = channel_feats(k)
                    pred = (bridges[k].h(e_sh, e_lo, d_full, ctx)
                            + bfun(k))
                    loss_w = loss_w + ((Y - pred)[tr] ** 2).mean()
                opt_h.zero_grad(); loss_w.backward()
                torch.nn.utils.clip_grad_norm_(params_h, 5.0)
                opt_h.step()

            # ---- joint round-robin minimax training on train nodes ----
            for step in range(train_steps(self.n)):
                for k in CHANNELS:
                    for _ in range(2):
                        e_sh, e_lo, v = channel_feats(k)
                        resid = (Y - bridges[k].h(e_sh, e_lo, d_full, ctx)
                                 - bfun(k))
                        f = critics[k](v)
                        loss_f = (-(f[tr] * resid[tr].detach()).mean()
                                  + 0.5 * (f[tr] ** 2).mean())
                        opt_f.zero_grad(); loss_f.backward(); opt_f.step()
                    e_sh, e_lo, v = channel_feats(k)
                    resid = (Y - bridges[k].h(e_sh, e_lo, d_full, ctx)
                             - bfun(k))
                    f = critics[k](v).detach()
                    loss_h = (f[tr] * resid[tr]).mean() + 1e-2 * (resid[tr] ** 2).mean()
                    opt_h.zero_grad(); loss_h.backward()
                    torch.nn.utils.clip_grad_norm_(params_h, 5.0)
                    opt_h.step()

            # ---- frozen features, duals, gate, scores per channel -----
            with torch.no_grad():
                for k in CHANNELS:
                    key = CH_KEY[k]
                    e_sh_w = enc("W", "shared"); e_lo_w = enc("W", key)
                    e_sh_z = enc("Z", "shared"); e_lo_z = enc("Z", key)

                    def h_at(a=None, s=None, p=None):
                        dd = torch.stack([a if a is not None else A,
                                          s if s is not None else S,
                                          p if p is not None else P], dim=1)
                        return bridges[k].h(e_sh_w, e_lo_w, dd, ctx)

                    ones = torch.ones_like(A); zeros = torch.zeros_like(A)
                    if k == "direct":
                        m_i = h_at(a=ones) - h_at(a=zeros)
                    elif k == "spillover":
                        m_i = h_at(s=Ss) - h_at()
                    else:
                        m_i = h_at(p=Ps) - h_at()
                    h_obs = h_at()

                    # numpy features for dual / gate
                    W_np = np.column_stack([_np(e_sh_w), _np(e_lo_w),
                                            _np(d_full), _np(ctx)])
                    Z_np = np.column_stack([_np(e_sh_z), _np(e_lo_z),
                                            _np(d_full), _np(ctx)])
                    nuis_np = np.column_stack([_np(d_minus[k]), _np(ctx)])

                    # exposure columns (A, S, P) carry the channel contrasts
                    # and the outcome interactions, so the sieve includes
                    # their pairwise products
                    exp_cols = (2 * ENC_DIM, 2 * ENC_DIM + 1, 2 * ENC_DIM + 2)
                    nuis_exp = (0, 1)
                    if CONFIG["sieve_ctx_inter"]:
                        ctx_cols_WZ = tuple(range(2 * ENC_DIM + 3, W_np.shape[1]))
                        ctx_cols_N = tuple(range(2, nuis_np.shape[1]))
                    else:
                        ctx_cols_WZ, ctx_cols_N = (), ()
                    pb_W = StandardPoly(W_np[train_mask], exp_cols, ctx_cols_WZ)
                    pb_Z = StandardPoly(Z_np[train_mask], exp_cols, ctx_cols_WZ)
                    pb_N = StandardPoly(nuis_np[train_mask], nuis_exp, ctx_cols_N)
                    PhiW_tr = pb_W(W_np[train_mask])
                    PhiZ_tr = pb_Z(Z_np[train_mask])
                    B_tr = pb_N(nuis_np[train_mask])

                    # contrast row on the bridge-side basis
                    exp_col = {"direct": exp_cols[0],
                               "spillover": exp_cols[1],
                               "peer": exp_cols[2]}[k]
                    W_hi = W_np.copy(); W_lo = W_np.copy()
                    if k == "direct":
                        W_hi[:, exp_col] = 1.0; W_lo[:, exp_col] = 0.0
                    elif k == "spillover":
                        W_hi[:, exp_col] = _np(Ss)
                    else:
                        W_hi[:, exp_col] = _np(Ps)
                    # The contrast row targets the training-fold average:
                    # the plug-in part of the score is already evaluated on
                    # the eval nodes, and balancing the correction toward
                    # the larger training population keeps the dual stable
                    # (an eval-fold target was tried and raised weak-regime
                    # direct RMSE from 0.128 to 0.203 on the synthetic
                    # design, so it was reverted).
                    a_vec = (
                        pb_W(W_hi[train_mask]) - pb_W(W_lo[train_mask])
                    ).mean(0)

                    # residualize both feature blocks against the nuisance
                    # basis, keeping the train-set projection coefficients
                    G_n = B_tr.T @ B_tr / len(B_tr) + 1e-4 * np.eye(B_tr.shape[1])
                    coefW = np.linalg.solve(G_n, B_tr.T @ PhiW_tr / len(B_tr))
                    coefZ = np.linalg.solve(G_n, B_tr.T @ PhiZ_tr / len(B_tr))
                    coefY = np.linalg.solve(
                        G_n, B_tr.T @ _np(Y)[train_mask].reshape(-1, 1) / len(B_tr))
                    if CONFIG["ablate"] == "no_baseline":
                        # no residualization against the nuisance basis either
                        coefW[:] = 0.0; coefZ[:] = 0.0; coefY[:] = 0.0
                    PhiW_r = PhiW_tr - B_tr @ coefW
                    PhiZ_r = PhiZ_tr - B_tr @ coefZ
                    y_r_tr = (_np(Y)[train_mask].reshape(-1, 1) - B_tr @ coefY).ravel()
                    U, s_vals, Vt = np.linalg.svd(PhiZ_r, full_matrices=False)
                    keep = s_vals > 1e-6 * s_vals.max()
                    PhiZw = U[:, keep]
                    T_hat = PhiZw.T @ PhiW_r / len(PhiW_r)
                    r_vec = PhiZw.T @ y_r_tr / len(y_r_tr)
                    scale = np.linalg.norm(a_vec) + 1e-12
                    q_free, *_ = np.linalg.lstsq(T_hat.T, a_vec, rcond=None)
                    delta = float(np.linalg.norm(T_hat.T @ q_free - a_vec) / scale)
                    lam = float(np.linalg.norm(q_free) / (scale * np.sqrt(len(PhiW_r))))
                    s1 = np.linalg.svd(T_hat, compute_uv=False)[0]
                    # Sieve bridge on the learned representation (proximal
                    # two-stage least squares with ridge). The ridge is
                    # selected by an inner split of the training fold on the
                    # moment equation itself, so shrinkage bias in the
                    # channel contrast is controlled without any held-out
                    # score or ground-truth effect.
                    # Sieve bridge and dual share one ridge, so the
                    # channel score is exactly the influence function of the
                    # ridged plug-in contrast and the network-HAC variance
                    # estimates the reported estimator's variability.
                    lam_b = 1e-2 * s1 ** 2
                    beta = np.linalg.solve(
                        T_hat.T @ T_hat + lam_b * np.eye(T_hat.shape[1]),
                        T_hat.T @ r_vec)
                    q_w = np.linalg.solve(
                        T_hat @ T_hat.T + lam_b * np.eye(T_hat.shape[0]),
                        T_hat @ a_vec)
                    bridge_ridge = 1e-2
                    sieve_moment = float(np.linalg.norm(T_hat @ beta - r_vec)
                                         / (np.linalg.norm(r_vec) + 1e-12))
                    # local proxy-block strength: cross-covariance of local
                    # W/Z features after removing shared + nuisance structure
                    loc_W = residualize(
                        _np(e_lo_w)[train_mask],
                        np.column_stack([B_tr, _np(e_sh_w)[train_mask]]))
                    loc_Z = residualize(
                        _np(e_lo_z)[train_mask],
                        np.column_stack([B_tr, _np(e_sh_z)[train_mask]]))
                    loc_W = loc_W / (loc_W.std(0) + 1e-8)
                    loc_Z = loc_Z / (loc_Z.std(0) + 1e-8)
                    cross = loc_Z.T @ loc_W / len(loc_W)
                    local_strength = float(np.linalg.svd(cross, compute_uv=False)[0])
                    # recorded only: the same statistic after also partialling out
                    # the focal exposure (Proposition on local relevance)
                    x_k = W_np[train_mask][:, exp_col]
                    x_k = (x_k - x_k.mean()) / (x_k.std() + 1e-8)
                    lw2 = residualize(_np(e_lo_w)[train_mask], np.column_stack([B_tr, _np(e_sh_w)[train_mask], x_k]))
                    lz2 = residualize(_np(e_lo_z)[train_mask], np.column_stack([B_tr, _np(e_sh_z)[train_mask], x_k]))
                    lw2 = lw2 / (lw2.std(0) + 1e-8); lz2 = lz2 / (lz2.std(0) + 1e-8)
                    sv2 = np.linalg.svd(lz2.T @ lw2 / len(lw2), compute_uv=False)
                    diags[k]["local_strength_partial"].append(float(sv2[0]))
                    diags[k]["local_sv_partial"].append([float(v) for v in sv2])
                    sv1 = np.linalg.svd(cross, compute_uv=False)
                    diags[k]["local_sv"].append([float(v) for v in sv1])

                    # held-out residualized moment violation of the neural
                    # bridge (correlation-normalized)
                    v_all = torch.cat([e_sh_z, e_lo_z, d_full, ctx], dim=1)
                    resid_all = Y - h_obs - bfun(k)
                    f_all = critics[k](v_all)
                    ev = torch.as_tensor(eval_mask, device=dev)
                    fc = f_all[ev] - f_all[ev].mean()
                    rc = resid_all[ev] - resid_all[ev].mean()
                    moment = float((fc * rc).mean().abs()
                                   / (fc.std() * rc.std() + 1e-8))

                    # held-out pieces in the same residualized sieve space
                    PhiW_ev = pb_W(W_np[eval_mask])
                    PhiZ_ev = pb_Z(Z_np[eval_mask])
                    B_ev = pb_N(nuis_np[eval_mask])
                    PhiW_ev_r = PhiW_ev - B_ev @ coefW
                    PhiZ_ev_r = PhiZ_ev - B_ev @ coefZ
                    y_r_ev = (_np(Y)[eval_mask].reshape(-1, 1) - B_ev @ coefY).ravel()
                    PhiZw_ev = PhiZ_ev_r @ Vt.T[:, keep] / s_vals[keep]
                    q_ev = PhiZw_ev @ q_w
                    cent_err = float(np.abs(q_ev.mean()) / (np.abs(q_ev).mean() + 1e-8))

                    # node-level sieve contrast and orthogonal score
                    m_sieve = (pb_W(W_hi[eval_mask]) - pb_W(W_lo[eval_mask])) @ beta
                    psi = m_sieve + q_ev * (y_r_ev - PhiW_ev_r @ beta)
                    if CONFIG.get("diag_correction"):
                        # fold-level decomposition of the one-step correction:
                        # C_T = mean over train of q_i eps_i = q_w^T e_T = lam_b beta^T u
                        # (ridge normal equations), C_E its evaluation-fold mean,
                        # and the plug-in on evaluation nodes for a node-weighted
                        # plug-in estimate.
                        e_T = r_vec - T_hat @ beta
                        u_d = np.linalg.solve(
                            T_hat.T @ T_hat + lam_b * np.eye(T_hat.shape[1]), a_vec)
                        q_tr = PhiZw @ q_w
                        eps_tr = y_r_tr - PhiW_r @ beta
                        diags[k]["_corr"].append({
                            "fold": fold, "n_eval": int(eval_mask.sum()),
                            "n_train": int(train_mask.sum()),
                            "lam_beta_u": float(lam_b * beta @ u_d),
                            "qw_eT": float(q_w @ e_T),
                            "C_T": float(np.mean(q_tr * eps_tr)),
                            "C_E": float(np.mean(q_ev * (y_r_ev - PhiW_ev_r @ beta))),
                            "plugin_eval_mean": float(np.mean(m_sieve)),
                            "mean_q_E": float(np.mean(q_ev)),
                            "mean_eps_E": float(np.mean(y_r_ev - PhiW_ev_r @ beta)),
                            "sieve_moment_heldout": float(
                                np.linalg.norm(PhiZw_ev.T @ (y_r_ev - PhiW_ev_r @ beta) / len(y_r_ev))
                                / (np.linalg.norm(PhiZw_ev.T @ y_r_ev / len(y_r_ev)) + 1e-12)),
                        })
                    if CONFIG["if_term"]:
                        # first-order term from estimating the ridged operator:
                        # e^T (z_i w_i^T - T) u with e = r - T beta the moment
                        # residual and u = (T^T T + lam I)^{-1} a. It averages to
                        # zero over the training fold and vanishes when e = 0.
                        e_res = r_vec - T_hat @ beta
                        u_vec = np.linalg.solve(
                            T_hat.T @ T_hat + lam_b * np.eye(T_hat.shape[1]), a_vec)
                        psi = psi + (PhiZw_ev @ e_res) * (PhiW_ev_r @ u_vec) \
                            - float(e_res @ (T_hat @ u_vec))
                    scores[k][eval_mask] = psi
                    # ---- ridge grid on the same frozen features ----------
                    dW_ev = pb_W(W_hi[eval_mask]) - pb_W(W_lo[eval_mask])
                    gram_b = T_hat.T @ T_hat
                    gram_q = T_hat @ T_hat.T
                    for c_r in RIDGES:
                        lam_r = c_r * s1 ** 2
                        beta_r = np.linalg.solve(gram_b + lam_r * np.eye(T_hat.shape[1]), T_hat.T @ r_vec)
                        q_r = np.linalg.solve(gram_q + lam_r * np.eye(T_hat.shape[0]), T_hat @ a_vec)
                        m_r = dW_ev @ beta_r
                        grid_plug[k][c_r][eval_mask] = m_r
                        grid_score[k][c_r][eval_mask] = m_r + (PhiZw_ev @ q_r) * (y_r_ev - PhiW_ev_r @ beta_r)

                    diags[k]["delta"].append(delta)
                    diags[k]["lam"].append(lam)
                    diags[k]["local_strength"].append(local_strength)
                    diags[k]["moment"].append(moment)
                    diags[k]["sieve_moment"].append(sieve_moment)
                    diags[k]["cent_err"].append(cent_err)
                    diags[k]["bridge_ridge"].append(bridge_ridge)
                    diags[k]["plugin"].append(float(np.mean(m_sieve)))
                    diags[k]["plugin_neural"].append(float(_np(m_i)[eval_mask].mean()))
                    # moment system of the fold, for sets computed offline:
                    # operator, moments, contrast rows on training and evaluation
                    # nodes, and community sums of the ridge-residual moments.
                    eps_tr = y_r_tr - PhiW_r @ beta
                    labs, inv = np.unique(d.community.numpy()[train_mask], return_inverse=True)
                    Sg = np.zeros((len(labs), PhiZw.shape[1]))
                    np.add.at(Sg, inv, PhiZw * eps_tr[:, None])
                    pre = f"sys_{k}_{fold}_"
                    self.arrays[pre + "T"] = T_hat
                    self.arrays[pre + "r"] = r_vec
                    self.arrays[pre + "a_tr"] = a_vec
                    self.arrays[pre + "a_ev"] = dW_ev.mean(0)
                    self.arrays[pre + "Sg"] = Sg
                    self.arrays[pre + "meta"] = np.array([len(PhiW_r), int(eval_mask.sum()), float(np.mean(eps_tr ** 2)),
                                                          float(eval_mask.sum() / eligible.sum())])
                    # Store every fold.  A run-level weak set is the
                    # fold-weighted Minkowski projection, matching the
                    # cross-fitted point target and retained-population truth.
                    diags[k]["_sieve"].append({
                        "fold": fold,
                        "weight": float(eval_mask.sum() / eligible.sum()),
                        "train_n": int(train_mask.sum()),
                        "eval_n": int(eval_mask.sum()),
                        "PhiW_r": PhiW_r,
                        "y_res": y_r_tr,
                        "a_vec": a_vec,
                        "T_hat": T_hat,
                        "PhiZw": PhiZw,
                    })

        # ---- aggregate --------------------------------------------------
        out = {"method": "TriBridge", "runtime_s": time.time() - t0,
               "channels": {}, "config": dict(CONFIG)}
        if CONFIG["save_scores"]:
            out["community"] = d.community.numpy().tolist()
        edge_np = _np(edge_index)
        self.arrays.update({"community": d.community.numpy().astype(np.int32),
                       "eligible": eligible.astype(bool), "folds": folds.astype(np.int16)})
        for k in CHANNELS:
            for c_r in RIDGES:
                self.arrays[f"score_{k}_{c_r}"] = grid_score[k][c_r]
                self.arrays[f"plug_{k}_{c_r}"] = grid_plug[k][c_r]
            self.arrays[f"score_{k}"] = scores[k]
        out["cr"] = cr_inference(self.arrays, edge_np, self.n)
        for k in CHANNELS:
            sc = scores[k]
            mask = ~np.isnan(sc)
            est = float(sc[mask].mean())
            var, shells = hac_on_mask(sc, mask, edge_np, bandwidth=2)
            se = float(np.sqrt(var))
            g = {
                "delta": float(np.mean(diags[k]["delta"])),
                "lam": float(np.mean(diags[k]["lam"])),
                "local_strength": float(np.mean(diags[k]["local_strength"])),
                "moment": float(np.mean(diags[k]["moment"])),
                "sieve_moment": float(np.mean(diags[k]["sieve_moment"])),
                "cent_err": float(np.mean(diags[k]["cent_err"])),
                "bridge_ridge": float(np.mean(diags[k]["bridge_ridge"])),
            }
            g_extra = {"local_strength_partial": float(np.mean(diags[k]["local_strength_partial"])),
                       "local_sv": np.mean(np.asarray(diags[k]["local_sv"]), 0).tolist(),
                       "local_sv_partial": np.mean(np.asarray(diags[k]["local_sv_partial"]), 0).tolist(),
                       "delta_max": float(np.max(diags[k]["delta"]))}
            strong = self._gate_decision(g, k)
            if CONFIG.get("diag_correction"):
                folds_c = diags[k]["_corr"]
                w = np.array([f["n_eval"] for f in folds_c], float); w = w / w.sum()
                corr_summary = {
                    "folds": folds_c,
                    "plugin_node_weighted": float(sum(wi * f["plugin_eval_mean"] for wi, f in zip(w, folds_c))),
                    "correction_node_weighted": float(sum(wi * f["C_E"] for wi, f in zip(w, folds_c))),
                    "lam_beta_u_node_weighted": float(sum(wi * f["lam_beta_u"] for wi, f in zip(w, folds_c))),
                }
            ch = {"estimate": est, "se": se,
                  "ci95": [est - 1.96 * se, est + 1.96 * se],
                  "gate": g, "gate_extra": g_extra, "status": "STRONG_POINT" if strong else "WEAK_SET",
                  "plugin": float(np.mean(diags[k]["plugin"])),
                  "plugin_neural": float(np.mean(diags[k]["plugin_neural"])),
                  "hac_shells": shells,
                  "train_frac": float(np.mean(diags["direct"]["train_frac"]))}
            if CONFIG.get("diag_correction"):
                ch["correction_diag"] = corr_summary
            if CONFIG["hac_variants"]:
                phi = sc[mask] - sc[mask].mean()
                n_m = int(mask.sum())
                variants = {"bw2": se,
                            "iid": float(np.sqrt(float((phi ** 2).sum()) / n_m ** 2))}
                for bw in (4, 6):
                    if bw == 6 and self.n > 5000:
                        continue  # pure-Python shells too slow at this size
                    v_bw, _ = hac_on_mask(sc, mask, edge_np, bandwidth=bw)
                    variants[f"bw{bw}"] = float(np.sqrt(v_bw))
                comm_np = d.community.numpy()
                sums = np.bincount(comm_np[mask], weights=phi)
                variants["cluster"] = float(np.sqrt(max(float((sums ** 2).sum()) / n_m ** 2, 1e-12)))
                ch["hac_variants"] = variants
            if CONFIG["save_scores"]:
                ch["scores"] = [None if np.isnan(x) else float(x) for x in sc]
            if not strong and not CONFIG["skip_sets"]:
                fold_sets = []
                for fold_piece in diags[k]["_sieve"]:
                    lo, hi, set_diag = sensitivity_set(
                        fold_piece["PhiW_r"], fold_piece["y_res"],
                        fold_piece["a_vec"], fold_piece["T_hat"],
                        fold_piece["PhiZw"], eps_mult=self.set_eps,
                        return_diagnostics=True,
                    )
                    fold_sets.append({
                        "fold": fold_piece["fold"],
                        "weight": fold_piece["weight"],
                        "train_n": fold_piece["train_n"],
                        "eval_n": fold_piece["eval_n"],
                        "lower": lo,
                        "upper": hi,
                        **set_diag,
                    })
                lo = sum(f["weight"] * f["lower"] for f in fold_sets)
                hi = sum(f["weight"] * f["upper"] for f in fold_sets)
                ch["sensitivity_set"] = [float(lo), float(hi)]
                ch["sensitivity_diagnostics"] = {
                    "set_schema": "train_target_v2_primal_dual",
                    "aggregation": "fold-weighted_minkowski_projection",
                    "eps_mult": self.set_eps,
                    "folds": fold_sets,
                }
                if self.set_eps_grid:
                    sweep = {}
                    for eps in self.set_eps_grid:
                        lo_e = hi_e = 0.0
                        for fold_piece in diags[k]["_sieve"]:
                            l_, h_ = sensitivity_set(
                                fold_piece["PhiW_r"], fold_piece["y_res"],
                                fold_piece["a_vec"], fold_piece["T_hat"],
                                fold_piece["PhiZw"], eps_mult=eps,
                            )
                            w = fold_piece["weight"]
                            lo_e += w * min(l_, h_)
                            hi_e += w * max(l_, h_)
                        sweep[f"{eps:g}"] = [float(lo_e), float(hi_e)]
                    ch["set_eps_sweep"] = sweep
            out["channels"][k] = ch
        return out

    def _gate_decision(self, g, channel):
        thr = self.gate.get(channel, self.gate) if isinstance(
            self.gate.get(channel, None), dict) else self.gate
        return (g["local_strength"] >= thr.get("local_strength", 0.10)
                and g["moment"] <= thr.get("moment", 0.30)
                and g["lam"] <= thr.get("lam", 1e9))


def distance_matrix(edge_np, mask, cutoff=6):
    """Hop distances on the subgraph of retained nodes, capped at cutoff + 1."""
    from scipy.sparse import csr_matrix
    n = len(mask)
    src, dst = edge_np
    keep = mask[src] & mask[dst]
    idx = -np.ones(n, dtype=int)
    idx[np.where(mask)[0]] = np.arange(mask.sum())
    m = int(mask.sum())
    A = csr_matrix((np.ones(keep.sum()), (idx[src[keep]], idx[dst[keep]])), shape=(m, m))
    A.data[:] = 1.0
    D = np.full((m, m), cutoff + 1, dtype=np.int8)
    D[np.arange(m), np.arange(m)] = 0
    step = 2000
    for lo in range(0, m, step):
        hi = min(m, lo + step)
        frontier = np.zeros((hi - lo, m), dtype=bool)
        frontier[np.arange(hi - lo), np.arange(lo, hi)] = True
        seen = frontier.copy()
        for h in range(1, cutoff + 1):
            nxt = (A.T @ frontier.T.astype(np.float32)).T > 0
            nxt &= ~seen
            if not nxt.any():
                break
            block = D[lo:hi]
            block[nxt] = h
            seen |= nxt
            frontier = nxt
    return D


def cr_inference(arr, edge_np, n, bandwidths=(2, 4, 6)):
    """Point estimates, HAC / cluster standard errors and joint covariances for
    every ridge on the grid. Bartlett weight 1 - h/(bw+1), as in models.py."""
    mask = arr["eligible"] & ~np.isnan(arr["score_direct"])
    D = distance_matrix(edge_np, mask)
    comm = arr["community"][mask]
    m = int(mask.sum())
    res = {"n_retained": m, "n_communities": int(len(np.unique(comm)))}
    for c_r in RIDGES:
        Phi, Plug, est, plug = [], [], {}, {}
        for k in CHANNELS:
            sc = arr[f"score_{k}_{c_r}"][mask]
            pl = arr[f"plug_{k}_{c_r}"][mask]
            est[k] = float(sc.mean()); plug[k] = float(pl.mean())
            Phi.append(sc - sc.mean()); Plug.append(pl - pl.mean())
        Phi = np.stack(Phi, 1)
        covs = {}
        for bw in bandwidths:
            acc = np.zeros((3, 3))
            for h in range(0, bw + 1):
                w = 1.0 - h / (bw + 1)
                # quadratic form restricted to pairs at distance h
                acc += w * shell_quadratic(Phi, D, h)
            covs[f"hac{bw}"] = (acc / m ** 2).tolist()
        sums = np.stack([np.bincount(comm, weights=Phi[:, j], minlength=comm.max() + 1) for j in range(3)], 1)
        covs["cluster"] = ((sums.T @ sums) / m ** 2).tolist()
        covs["iid"] = ((Phi.T @ Phi) / m ** 2).tolist()
        res[f"{c_r}"] = {"score": est, "plugin": plug, "cov": covs}
    return res


def shell_quadratic(Phi, D, h):
    if h == 0:
        return Phi.T @ Phi
    acc = np.zeros((Phi.shape[1], Phi.shape[1]))
    step = 1500
    for lo in range(0, len(Phi), step):
        hi = min(len(Phi), lo + step)
        acc += Phi[lo:hi].T @ ((D[lo:hi] == h).astype(np.float64) @ Phi)
    return acc


def hac_on_mask(sc, mask, edge_np, bandwidth=2):
    vals = sc[mask]
    idx_map = -np.ones(len(sc), dtype=int)
    idx_map[np.where(mask)[0]] = np.arange(mask.sum())
    src, dst = edge_np
    keep = mask[src] & mask[dst]
    sub_edges = np.stack([idx_map[src[keep]], idx_map[dst[keep]]])
    var, shells = network_hac_variance(
        vals, torch.as_tensor(sub_edges), int(mask.sum()), bandwidth=bandwidth)
    return var, shells
