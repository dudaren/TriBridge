"""Camera-ready baselines.

joint_pci   same training path as tribridge/baselines.py. The set-valued
            comparator Joint-PCI-Set accepts a tolerance multiplier list and the
            run records the joint operator's row-space residual and minimum dual
            norm for each channel contrast.
naive_gnn, attn_gnn (GITE-3E)
            same training path as tribridge/baselines.py. The contrast switches
            the exposures of one unit at a time: neighbor messages stay at their
            observed values. The frozen version re-encoded the graph with every
            unit switched, which moved the neighbors' treatments together with
            the unit's own and measured a different quantity.
gdis        paper-derived adaptation of gDIS (Du et al., ICML 2025) for the
            shared own-treatment target: two attention-GNN stages, HSIC, full
            sample training, one-unit treatment intervention. GPU version of the
            protocol frozen on 2026-10-05.
separate_pci uses the shared baseline implementation.
oracle uses the latent-state regression below without community dummies.
"""
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from tribridge.baselines import run_baseline as run_frozen
from tribridge.dgp import shifted_exposures
from tribridge.estimator import (BUFFER_RADIUS, NUM_FOLDS, StandardPoly, _np,
                                 buffer_mask, community_folds, train_steps)
from tribridge.models import CHANNELS, AttnSage, Critic, MeanSage, mlp, sensitivity_set

ENC_DIM, HIDDEN = 8, 32
NAMES = {"joint_pci": "Joint-PCI", "separate_pci": "Separate-PCI", "naive_gnn": "Naive-GNN",
         "attn_gnn": "GITE-3E", "oracle": "Oracle-U", "gdis": "gDIS"}


def _finish(name, plug, t0, arrays):
    out = {"method": name, "runtime_s": time.time() - t0, "channels": {}}
    for k in CHANNELS:
        sc = plug[k]; mask = ~np.isnan(sc)
        if mask.any():
            out["channels"][k] = {"estimate": float(sc[mask].mean()), "status": "POINT"}
            arrays[f"plug_{k}"] = sc
    return out


# --- unit-level forward passes of the two plain-regression encoders --------
def sage_unit(enc, x_self, x_nbr, edge_index, n):
    src, dst = edge_index
    agg = torch.zeros(n, x_nbr.shape[1], device=x_self.device).index_add_(0, dst, x_nbr[src])
    deg = torch.zeros(n, device=x_self.device).index_add_(0, dst, torch.ones_like(dst, dtype=torch.float32))
    deg = deg.clamp(min=1.0).unsqueeze(1)
    return F.gelu(enc.norm(enc.lin_self(x_self) + enc.lin_nbr(agg / deg)))


def attn_unit(enc, x_self, x_nbr, edge_index, n):
    src, dst = edge_index
    hs = enc.lin_self(x_self); hn = enc.lin_nbr(x_nbr)
    e = F.leaky_relu(enc.att(torch.cat([hs[dst], hn[src]], dim=1)).squeeze(-1), 0.2)
    e = e - e.max(); w = torch.exp(e)
    denom = torch.zeros(n, device=x_self.device).index_add_(0, dst, w).clamp(min=1e-8)
    agg = torch.zeros(n, hn.shape[1], device=x_self.device).index_add_(0, dst, hn[src] * (w / denom[dst]).unsqueeze(1))
    deg = torch.zeros(n, device=x_self.device).index_add_(0, dst, torch.ones_like(dst, dtype=torch.float32))
    amp = enc.scale(torch.log1p(deg).unsqueeze(1))
    return F.gelu(enc.norm(hs + agg + amp))


def run_plain_gnn(method, data, dev, arrays):
    d = data; n = d.outcome.shape[0]
    edge_index = d.edge_index.to(dev); ctx = d.context.to(dev)
    A = d.treatment.to(dev); S = d.S.to(dev); P = d.P.to(dev); Y = d.outcome.to(dev)
    Ss, Ps = (t.to(dev) for t in shifted_exposures(d))
    eligible = d.eligible.numpy(); folds = community_folds(d.community.numpy())
    plug = {k: np.full(n, np.nan) for k in CHANNELS}
    stored = {k: np.full(n, np.nan) for k in CHANNELS}
    t0 = time.time()
    unit = attn_unit if method == "attn_gnn" else sage_unit
    for fold in range(NUM_FOLDS):
        eval_mask = (folds == fold) & eligible
        buf = buffer_mask(_np(edge_index), eval_mask, n, radius=BUFFER_RADIUS)
        tr = torch.as_tensor(~buf & eligible, device=dev)
        torch.manual_seed(1000 + fold)
        X = torch.cat([torch.stack([A, S, P], dim=1), ctx], dim=1)
        enc = (AttnSage if method == "attn_gnn" else MeanSage)(X.shape[1], 2 * ENC_DIM).to(dev)
        head = mlp(2 * ENC_DIM + 3 + ctx.shape[1], HIDDEN, 1).to(dev)
        opt = torch.optim.AdamW(list(enc.parameters()) + list(head.parameters()), lr=1e-3, weight_decay=1e-4)

        def h_all(a, s, p):
            dd = torch.stack([a, s, p], dim=1)
            e = enc(torch.cat([dd, ctx], dim=1), edge_index, n)
            return head(torch.cat([e, dd, ctx], dim=1)).squeeze(-1)

        def h_one(a, s, p):
            dd = torch.stack([a, s, p], dim=1)
            e = unit(enc, torch.cat([dd, ctx], dim=1), X, edge_index, n)
            return head(torch.cat([e, dd, ctx], dim=1)).squeeze(-1)

        for _ in range(train_steps(n) * 2):
            loss = ((Y - h_all(A, S, P))[tr] ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            ones, zeros = torch.ones_like(A), torch.zeros_like(A)
            for store, h in ((plug, h_one), (stored, h_all)):
                con = {"direct": h(ones, S, P) - h(zeros, S, P),
                       "spillover": h(A, Ss, P) - h(A, S, P),
                       "peer": h(A, S, Ps) - h(A, S, P)}
                for k in CHANNELS:
                    store[k][eval_mask] = _np(con[k])[eval_mask]
    out = _finish(NAMES[method], plug, t0, arrays)
    for k in CHANNELS:
        m = ~np.isnan(stored[k])
        out["channels"][k]["estimate_all_units_switched"] = float(stored[k][m].mean())
    return out


# --- Joint-PCI with a multiplier list and contrast diagnostics --------------
def run_joint(data, dev, arrays, eps_list=(1.5,), set_channels=CHANNELS):
    d = data; n = d.outcome.shape[0]
    edge_index = d.edge_index.to(dev); ctx = d.context.to(dev)
    enc_cols = list(d.encoder_context) or list(range(ctx.shape[1]))
    ctx_enc = ctx[:, enc_cols]
    A = d.treatment.to(dev); S = d.S.to(dev); P = d.P.to(dev); Y = d.outcome.to(dev)
    Ss, Ps = (t.to(dev) for t in shifted_exposures(d))
    eligible = d.eligible.numpy(); folds = community_folds(d.community.numpy()); d_ctx = ctx.shape[1]
    plug = {k: np.full(n, np.nan) for k in CHANNELS}
    bounds = {e: {k: [] for k in set_channels} for e in eps_list}
    diag = {k: {"delta": [], "dual_norm": []} for k in CHANNELS}
    weights = []
    t0 = time.time()
    for fold in range(NUM_FOLDS):
        eval_mask = (folds == fold) & eligible
        buf = buffer_mask(_np(edge_index), eval_mask, n, radius=BUFFER_RADIUS)
        train_mask = ~buf & eligible
        tr = torch.as_tensor(train_mask, device=dev)
        torch.manual_seed(1000 + fold)
        W_all = torch.cat([d.W[b].to(dev) for b in ("shared", "D", "S", "P")], dim=1)
        Z_all = torch.cat([d.Z[b].to(dev) for b in ("shared", "D", "S", "P")], dim=1)
        encW = MeanSage(W_all.shape[1] + ctx_enc.shape[1], 2 * ENC_DIM).to(dev)
        encZ = MeanSage(Z_all.shape[1] + ctx_enc.shape[1], 2 * ENC_DIM).to(dev)
        head = mlp(2 * ENC_DIM + 3 + d_ctx, HIDDEN, 1).to(dev)
        critic = Critic(2 * ENC_DIM + 3 + d_ctx, HIDDEN).to(dev)
        opt_h = torch.optim.AdamW(list(encW.parameters()) + list(head.parameters()), lr=1e-3, weight_decay=1e-4)
        opt_f = torch.optim.AdamW(list(encZ.parameters()) + list(critic.parameters()), lr=5e-4, weight_decay=1e-4)

        def h_fn(a, s, p):
            e = encW(torch.cat([W_all, ctx_enc], dim=1), edge_index, n)
            return head(torch.cat([e, torch.stack([a, s, p], dim=1), ctx], dim=1)).squeeze(-1)

        for _ in range(train_steps(n) // 2):
            loss_w = ((Y - h_fn(A, S, P))[tr] ** 2).mean()
            opt_h.zero_grad(); loss_w.backward(); opt_h.step()
        for _ in range(train_steps(n)):
            for _ in range(2):
                ez = encZ(torch.cat([Z_all, ctx_enc], dim=1), edge_index, n)
                f = critic(torch.cat([ez, torch.stack([A, S, P], dim=1), ctx], dim=1))
                resid = Y - h_fn(A, S, P)
                loss_f = -(f[tr] * resid[tr].detach()).mean() + 0.5 * (f[tr] ** 2).mean()
                opt_f.zero_grad(); loss_f.backward(); opt_f.step()
            ez = encZ(torch.cat([Z_all, ctx_enc], dim=1), edge_index, n)
            f = critic(torch.cat([ez, torch.stack([A, S, P], dim=1), ctx], dim=1)).detach()
            resid = Y - h_fn(A, S, P)
            loss_h = (f[tr] * resid[tr]).mean() + 1e-2 * (resid[tr] ** 2).mean()
            opt_h.zero_grad(); loss_h.backward(); opt_h.step()
        with torch.no_grad():
            ones, zeros = torch.ones_like(A), torch.zeros_like(A)
            con = {"direct": h_fn(ones, S, P) - h_fn(zeros, S, P),
                   "spillover": h_fn(A, Ss, P) - h_fn(A, S, P),
                   "peer": h_fn(A, S, Ps) - h_fn(A, S, P)}
            for k in CHANNELS:
                plug[k][eval_mask] = _np(con[k])[eval_mask]
            d_full = torch.stack([A, S, P], dim=1)
            e_w = encW(torch.cat([W_all, ctx_enc], dim=1), edge_index, n)
            e_z = encZ(torch.cat([Z_all, ctx_enc], dim=1), edge_index, n)
        W_np = np.column_stack([_np(e_w), _np(d_full), _np(ctx)])
        Z_np = np.column_stack([_np(e_z), _np(d_full), _np(ctx)])
        exp_cols = (2 * ENC_DIM, 2 * ENC_DIM + 1, 2 * ENC_DIM + 2)
        pb_w = StandardPoly(W_np[train_mask], exp_cols); pb_z = StandardPoly(Z_np[train_mask], exp_cols)
        phi_w = pb_w(W_np[train_mask]); phi_z = pb_z(Z_np[train_mask])
        U_z, s_z, _ = np.linalg.svd(phi_z, full_matrices=False)
        keep_z = s_z > 1e-6 * s_z.max()
        phi_zw = U_z[:, keep_z]
        T_joint = phi_zw.T @ phi_w / len(phi_w)
        y_train = _np(Y)[train_mask]
        weights.append(float(eval_mask.sum() / eligible.sum()))
        r_joint = phi_zw.T @ y_train / len(y_train)
        s1 = np.linalg.svd(T_joint, compute_uv=False)[0]
        beta_j = np.linalg.solve(T_joint.T @ T_joint + 1e-2 * s1 ** 2 * np.eye(T_joint.shape[1]), T_joint.T @ r_joint)
        eps_j = y_train - phi_w @ beta_j
        labs, inv = np.unique(d.community.numpy()[train_mask], return_inverse=True)
        Sg = np.zeros((len(labs), phi_zw.shape[1])); np.add.at(Sg, inv, phi_zw * eps_j[:, None])
        arrays[f"sys_{fold}_T"] = T_joint; arrays[f"sys_{fold}_r"] = r_joint; arrays[f"sys_{fold}_Sg"] = Sg
        arrays[f"sys_{fold}_meta"] = np.array([len(phi_w), int(eval_mask.sum()), float(np.mean(eps_j ** 2)), weights[-1]])
        for k, exp_col in zip(CHANNELS, exp_cols):
            W_hi = W_np.copy(); W_lo = W_np.copy()
            if k == "direct":
                W_hi[:, exp_col] = 1.0; W_lo[:, exp_col] = 0.0
            elif k == "spillover":
                W_hi[:, exp_col] = _np(Ss)
            else:
                W_hi[:, exp_col] = _np(Ps)
            a_vec = (pb_w(W_hi[eval_mask]) - pb_w(W_lo[eval_mask])).mean(0)
            arrays[f"sys_{fold}_a_{k}"] = a_vec
            scale = np.linalg.norm(a_vec) + 1e-12
            q, *_ = np.linalg.lstsq(T_joint.T, a_vec, rcond=None)
            diag[k]["delta"].append(float(np.linalg.norm(T_joint.T @ q - a_vec) / scale))
            diag[k]["dual_norm"].append(float(np.linalg.norm(q) / (scale * np.sqrt(len(phi_w)))))
            if k in set_channels:
                for e in eps_list:
                    bounds[e][k].append(sensitivity_set(phi_w, y_train, a_vec, T_joint, phi_zw, eps_mult=e, B_cap=25.0))
    out = _finish("Joint-PCI", plug, t0, arrays)
    out["joint_sets"] = {f"{e:g}": {k: [float(sum(w * b[0] for w, b in zip(weights, bounds[e][k]))),
                                        float(sum(w * b[1] for w, b in zip(weights, bounds[e][k])))]
                                    for k in set_channels} for e in eps_list}
    out["joint_contrast_diagnostics"] = {k: {kk: vv for kk, vv in diag[k].items()} for k in CHANNELS}
    return out


# --- gDIS adaptation ---------------------------------------------------------
S1_EPOCHS, S2_EPOCHS, LR, H1, H2, HSIC_LAMBDA, LEAKY = 200, 180, 1e-3, 8, 32, 0.3, 0.2


def seg_softmax(e, dst, n):
    """Per-destination softmax over the last dimension, batched."""
    B = e.shape[0]
    idx = dst.unsqueeze(0).expand(B, -1)
    emax = torch.full((B, n), float("-inf"), device=e.device).scatter_reduce(1, idx, e, reduce="amax", include_self=True)
    ex = (e - emax.gather(1, idx)).exp()
    den = torch.zeros(B, n, device=e.device).index_add_(1, dst, ex)
    return ex / (den.gather(1, idx) + 1e-16)


class GAT(nn.Module):
    def __init__(self, d_in, d_out, act):
        super().__init__()
        self.lin = nn.Linear(d_in, d_out, bias=False)
        self.a_src = nn.Linear(d_out, 1, bias=False)
        self.a_dst = nn.Linear(d_out, 1, bias=False)
        self.bias = nn.Parameter(torch.zeros(d_out))
        self.act = act

    def forward(self, x, src, dst, n):           # x: [B, n, d]
        h = self.lin(x)
        e = F.leaky_relu((self.a_src(h)[:, src] + self.a_dst(h)[:, dst]).squeeze(-1), LEAKY)
        a = seg_softmax(e, dst, n).unsqueeze(-1)
        out = torch.zeros(h.shape[0], n, h.shape[2], device=h.device).index_add_(1, dst, a * h[:, src])
        out = out + self.bias
        return self.act(out) if self.act is not None else out


class Stage1(nn.Module):
    def __init__(self, d_in):
        super().__init__()
        self.g1, self.g2 = GAT(d_in, H1, F.elu), GAT(H1, H1, None)
        self.fc = nn.Linear(H1, 1)

    def forward(self, x, src, dst, n):
        return self.fc(self.g2(self.g1(x, src, dst, n), src, dst, n)).squeeze(-1)


class Stage2(nn.Module):
    def __init__(self, d_in, d_x):
        super().__init__()
        self.g1, self.g2 = GAT(d_in, H2, F.elu), GAT(H2, H2, None)
        self.head = nn.Sequential(nn.Linear(H2 + d_x + 1, H2), nn.ReLU(), nn.Linear(H2, H2), nn.ReLU(), nn.Linear(H2, 1))

    def embed(self, x, src, dst, n):
        return self.g2(self.g1(x, src, dst, n), src, dst, n)

    def head_forward(self, emb, xi, ti):
        return self.head(torch.cat([emb, xi, ti.unsqueeze(-1)], dim=-1)).squeeze(-1)


def run_gdis(data, dev, arrays, batch=None):
    d = data; n = d.outcome.shape[0]
    t0 = time.time()
    T = d.treatment.to(dev); Y = d.outcome.to(dev); elig = d.eligible.bool().to(dev)
    src, dst = d.edge_index[0].to(dev), d.edge_index[1].to(dev)
    order = ("shared", "D", "S", "P")
    blocks = [d.context] + [d.W[k] for k in order] + [d.Z[k] for k in order]
    Xraw = torch.cat([b if b.ndim == 2 else b.unsqueeze(1) for b in blocks], dim=1).to(dev)
    X = (Xraw - Xraw[elig].mean(0)) / Xraw[elig].std(0).clamp_min(1e-8)
    d_x = X.shape[1]
    with torch.no_grad():
        nrm = X.norm(dim=1).clamp_min(1e-12)
        cos = (X[src] * X[dst]).sum(1) / (nrm[src] * nrm[dst])
        w = seg_softmax(cos.unsqueeze(0), dst, n).squeeze(0)
        Wt = torch.zeros(n, device=dev).index_add_(0, dst, w * T[src])
        Wy = torch.zeros(n, device=dev).index_add_(0, dst, w * Y[src])
        Wx = torch.zeros(n, d_x, device=dev).index_add_(0, dst, w.unsqueeze(1) * X[src])
    sl = torch.arange(n, device=dev)
    gsrc, gdst = torch.cat([src, sl]), torch.cat([dst, sl])
    s1in = torch.cat([Wt.unsqueeze(1), Wx], dim=1).unsqueeze(0)
    f1 = Stage1(s1in.shape[2]).to(dev)
    opt1 = torch.optim.Adam(f1.parameters(), lr=LR)
    for _ in range(S1_EPOCHS):
        pred = f1(s1in, gsrc, gdst, n)[0]
        loss = ((pred[elig] - Wy[elig]) ** 2).mean()
        opt1.zero_grad(); loss.backward(); opt1.step()
    with torch.no_grad():
        predWy = f1(s1in, gsrc, gdst, n)[0].detach()
    m = int(elig.sum())
    with torch.no_grad():
        Xe = X[elig]; sq = (Xe * Xe).sum(1)
        D2 = (sq[:, None] + sq[None, :] - 2 * Xe @ Xe.t()).clamp_min(0)
        iu = torch.triu_indices(m, m, 1, device=dev)
        dd = D2[iu[0], iu[1]].sqrt(); dd = dd[dd > 0]
        gamma = float(dd.sort().values[(dd.numel() - 1) // 2].clamp_min(1e-6))
        K = torch.exp(-D2 / (2 * gamma * gamma))
        Kc = K - K.mean(0, keepdim=True) - K.mean(1, keepdim=True) + K.mean()
        del D2, K, dd, iu
    s2in = torch.cat([predWy.unsqueeze(1), Wt.unsqueeze(1), Wx], dim=1).unsqueeze(0)
    f2 = Stage2(s2in.shape[2], d_x).to(dev)
    opt2 = torch.optim.Adam(f2.parameters(), lr=LR)
    for _ in range(S2_EPOCHS):
        emb = f2.embed(s2in, gsrc, gdst, n)
        yhat = f2.head_forward(emb, X.unsqueeze(0), T.unsqueeze(0))[0]
        mse = ((yhat[elig] - Y[elig]) ** 2).mean()
        He = emb[0][elig]; sqh = (He * He).sum(1)
        D2h = (sqh[:, None] + sqh[None, :] - 2 * He @ He.t()).clamp_min(0)
        hsic = (Kc * torch.exp(-D2h / (2 * gamma * gamma))).sum() / ((m - 1) ** 2)
        loss = mse + HSIC_LAMBDA * hsic
        opt2.zero_grad(); loss.backward(); opt2.step()
    del Kc
    ids = torch.nonzero(elig, as_tuple=False).squeeze(1)
    batch = batch or (64 if n <= 2500 else 16)
    score = np.full(n, np.nan)
    with torch.no_grad():
        emb_f = f2.embed(s2in, gsrc, gdst, n)
        y_f = f2.head_forward(emb_f, X.unsqueeze(0), T.unsqueeze(0))[0]
        for lo in range(0, len(ids), batch):
            ii = ids[lo:lo + batch]; B = len(ii); rng = torch.arange(B, device=dev)
            Tcf = T.unsqueeze(0).repeat(B, 1); Tcf[rng, ii] = 1.0 - T[ii]
            Wtcf = torch.zeros(B, n, device=dev).index_add_(1, dst, w.unsqueeze(0) * Tcf[:, src])
            Wxb = Wx.unsqueeze(0).expand(B, -1, -1)
            pw = f1(torch.cat([Wtcf.unsqueeze(2), Wxb], dim=2), gsrc, gdst, n)
            emb = f2.embed(torch.cat([pw.unsqueeze(2), Wtcf.unsqueeze(2), Wxb], dim=2), gsrc, gdst, n)
            y_cf = f2.head_forward(emb[rng, ii], X[ii], Tcf[rng, ii])
            t = T[ii]
            score[ii.cpu().numpy()] = torch.where(t > 0.5, y_f[ii] - y_cf, y_cf - y_f[ii]).cpu().numpy()
    plug = {k: np.full(n, np.nan) for k in CHANNELS}
    plug["direct"] = score
    out = _finish("gDIS", plug, t0, arrays)
    out["hsic_gamma"] = gamma
    return out


# --- Oracle-U ----------------------------------------------------------------
def run_oracle(data, dev, arrays):
    """Outcome regression on the true latent states, context and exposures.
    The frozen version also used community dummies, which are never active in
    training for a held-out community and drove its direct error to 0.33 on
    LastFM. Inputs are standardized on the training nodes."""
    d = data; n = d.outcome.shape[0]; t0 = time.time()
    ctx = d.context.to(dev); A = d.treatment.to(dev); S = d.S.to(dev); P = d.P.to(dev); Y = d.outcome.to(dev)
    Ss, Ps = (t.to(dev) for t in shifted_exposures(d))
    eligible = d.eligible.numpy(); folds = community_folds(d.community.numpy())
    U = torch.cat([d.latents["U0"].to(dev), d.latents["UD"].to(dev), d.latents["USbar"].to(dev).unsqueeze(1), d.latents["UPbar"].to(dev).unsqueeze(1)], dim=1)
    plug = {k: np.full(n, np.nan) for k in CHANNELS}
    for fold in range(NUM_FOLDS):
        eval_mask = (folds == fold) & eligible
        tr = torch.as_tensor(~buffer_mask(_np(d.edge_index), eval_mask, n, radius=BUFFER_RADIUS) & eligible, device=dev)
        torch.manual_seed(1000 + fold)
        X = torch.cat([U, torch.stack([A, S, P], dim=1), ctx], dim=1)
        mu, sd = X[tr].mean(0), X[tr].std(0).clamp_min(1e-6)
        head = mlp(X.shape[1], 2 * HIDDEN, 1, layers=3).to(dev)
        opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-4)

        def h_fn(a, s, p):
            return head((torch.cat([U, torch.stack([a, s, p], dim=1), ctx], dim=1) - mu) / sd).squeeze(-1)

        for _ in range(train_steps(n) * 2):
            loss = ((Y - h_fn(A, S, P))[tr] ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            con = {"direct": h_fn(torch.ones_like(A), S, P) - h_fn(torch.zeros_like(A), S, P),
                   "spillover": h_fn(A, Ss, P) - h_fn(A, S, P), "peer": h_fn(A, S, Ps) - h_fn(A, S, P)}
            for k in CHANNELS:
                plug[k][eval_mask] = _np(con[k])[eval_mask]
    return _finish("Oracle-U", plug, t0, arrays)


def run(method, data, dev, arrays, **kw):
    if method == "joint_pci":
        return run_joint(data, dev, arrays, **kw)
    if method in ("naive_gnn", "attn_gnn"):
        return run_plain_gnn(method, data, dev, arrays)
    if method == "gdis":
        return run_gdis(data, dev, arrays)
    if method == "oracle":
        return run_oracle(data, dev, arrays)
    out = run_frozen(method, data, dev)
    return out
