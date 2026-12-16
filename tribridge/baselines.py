"""Baselines under the same folds, buffers, population, and budget:
Joint-PCI (one concatenated proximal bridge), Separate-PCI (three plain
bridges without residualized baselines or duals), Naive-Joint-GNN (outcome
GNN without proxies or moments), Oracle-U (true latent states observed).
All report plug-in contrasts on held-out retained nodes.
"""

import collections
import time

import numpy as np
import torch

from .dgp import NetworkCausalData, shifted_exposures
from .estimator import (BUFFER_RADIUS, NUM_FOLDS, StandardPoly, _np, buffer_mask,
                        community_folds, train_steps)
from .models import (CHANNELS, AttnSage, Critic, MeanSage, mlp,
                     sensitivity_set)

ENC_DIM = 8
HIDDEN = 32


def _contrasts(h_fn, A, S, P, Ss, Ps):
    ones = torch.ones_like(A); zeros = torch.zeros_like(A)
    return {
        "direct": h_fn(zeros + 1.0, S, P) - h_fn(zeros, S, P),
        "spillover": h_fn(A, Ss, P) - h_fn(A, S, P),
        "peer": h_fn(A, S, Ps) - h_fn(A, S, P),
    }


def _finish(name, plugin_scores, t0):
    out = {"method": name, "runtime_s": time.time() - t0, "channels": {}}
    for k in CHANNELS:
        sc = plugin_scores[k]
        mask = ~np.isnan(sc)
        out["channels"][k] = {"estimate": float(sc[mask].mean()),
                              "status": "POINT"}
    return out


def run_baseline(method: str, data: NetworkCausalData, device):
    d = data
    dev = device
    n = d.outcome.shape[0]
    edge_index = d.edge_index.to(dev)
    ctx = d.context.to(dev)
    enc_cols = list(d.encoder_context) or list(range(ctx.shape[1]))
    ctx_enc = ctx[:, enc_cols]
    A = d.treatment.to(dev); S = d.S.to(dev); P = d.P.to(dev)
    Y = d.outcome.to(dev)
    S_shift, P_shift = shifted_exposures(d)
    Ss = S_shift.to(dev); Ps = P_shift.to(dev)
    eligible = d.eligible.numpy()
    folds = community_folds(d.community.numpy())
    d_ctx = ctx.shape[1]
    plugin = {k: np.full(n, np.nan) for k in CHANNELS}
    joint_set_folds = []
    t0 = time.time()

    for fold in range(NUM_FOLDS):
        eval_mask = (folds == fold) & eligible
        buf = buffer_mask(_np(edge_index), eval_mask, n, radius=BUFFER_RADIUS)
        train_mask = ~buf & eligible
        tr = torch.as_tensor(train_mask, device=dev)
        torch.manual_seed(1000 + fold)

        if method == "joint_pci":
            W_all = torch.cat([d.W[b].to(dev) for b in ("shared", "D", "S", "P")], dim=1)
            Z_all = torch.cat([d.Z[b].to(dev) for b in ("shared", "D", "S", "P")], dim=1)
            encW = MeanSage(W_all.shape[1] + ctx_enc.shape[1], 2 * ENC_DIM).to(dev)
            encZ = MeanSage(Z_all.shape[1] + ctx_enc.shape[1], 2 * ENC_DIM).to(dev)
            head = mlp(2 * ENC_DIM + 3 + d_ctx, HIDDEN, 1).to(dev)
            critic = Critic(2 * ENC_DIM + 3 + d_ctx, HIDDEN).to(dev)
            opt_h = torch.optim.AdamW(
                list(encW.parameters()) + list(head.parameters()),
                lr=1e-3, weight_decay=1e-4)
            opt_f = torch.optim.AdamW(
                list(encZ.parameters()) + list(critic.parameters()),
                lr=5e-4, weight_decay=1e-4)

            def h_fn(a, s, p):
                e = encW(torch.cat([W_all, ctx_enc], dim=1), edge_index, n)
                return head(torch.cat([e, torch.stack([a, s, p], dim=1), ctx],
                                      dim=1)).squeeze(-1)

            # matched warm start: TriBridge fits h+b by plain regression
            # for half the minimax budget before the game starts, so the
            # proximal baselines get the same head start
            for _ in range(train_steps(n) // 2):
                loss_w = ((Y - h_fn(A, S, P))[tr] ** 2).mean()
                opt_h.zero_grad(); loss_w.backward(); opt_h.step()

            for _ in range(train_steps(n)):
                for _ in range(2):
                    ez = encZ(torch.cat([Z_all, ctx_enc], dim=1), edge_index, n)
                    f = critic(torch.cat([ez, torch.stack([A, S, P], dim=1),
                                          ctx], dim=1))
                    resid = Y - h_fn(A, S, P)
                    loss_f = -(f[tr] * resid[tr].detach()).mean() \
                        + 0.5 * (f[tr] ** 2).mean()
                    opt_f.zero_grad(); loss_f.backward(); opt_f.step()
                ez = encZ(torch.cat([Z_all, ctx_enc], dim=1), edge_index, n)
                f = critic(torch.cat([ez, torch.stack([A, S, P], dim=1),
                                      ctx], dim=1)).detach()
                resid = Y - h_fn(A, S, P)
                loss_h = (f[tr] * resid[tr]).mean() + 1e-2 * (resid[tr] ** 2).mean()
                opt_h.zero_grad(); loss_h.backward(); opt_h.step()
            with torch.no_grad():
                con = _contrasts(h_fn, A, S, P, Ss, Ps)
                for k in CHANNELS:
                    plugin[k][eval_mask] = _np(con[k])[eval_mask]

                # Joint-PCI-Set (adapted): reuse this fitted joint bridge,
                # freeze its W/Z representations, and impose one joint
                # finite-sieve moment constraint.  The three intervals
                # below are coordinate projections of the same feasible
                # bridge set, not three separately fitted sets.
                d_full = torch.stack([A, S, P], dim=1)
                e_w = encW(torch.cat([W_all, ctx_enc], dim=1), edge_index, n)
                e_z = encZ(torch.cat([Z_all, ctx_enc], dim=1), edge_index, n)
                W_np = np.column_stack([_np(e_w), _np(d_full), _np(ctx)])
                Z_np = np.column_stack([_np(e_z), _np(d_full), _np(ctx)])
                exp_cols = (2 * ENC_DIM, 2 * ENC_DIM + 1,
                            2 * ENC_DIM + 2)
                pb_w = StandardPoly(W_np[train_mask], exp_cols)
                pb_z = StandardPoly(Z_np[train_mask], exp_cols)
                phi_w = pb_w(W_np[train_mask])
                phi_z = pb_z(Z_np[train_mask])
                U_z, s_z, Vt_z = np.linalg.svd(phi_z, full_matrices=False)
                keep_z = s_z > 1e-6 * s_z.max()
                phi_zw = U_z[:, keep_z]
                T_joint = phi_zw.T @ phi_w / len(phi_w)
                y_train = _np(Y)[train_mask]
                fold_bounds = {}
                for k, exp_col in zip(CHANNELS, exp_cols):
                    W_hi = W_np.copy()
                    W_lo = W_np.copy()
                    if k == "direct":
                        W_hi[:, exp_col] = 1.0
                        W_lo[:, exp_col] = 0.0
                    elif k == "spillover":
                        W_hi[:, exp_col] = _np(Ss)
                    else:
                        W_hi[:, exp_col] = _np(Ps)
                    # The basis/moment fit is training-only, while the target
                    # contrast is defined on this fold's retained eval nodes.
                    a_vec = (
                        pb_w(W_hi[eval_mask]) - pb_w(W_lo[eval_mask])
                    ).mean(0)
                    lo, hi, diagnostics = sensitivity_set(
                        phi_w, y_train, a_vec, T_joint, phi_zw,
                        eps_mult=1.5, B_cap=25.0,
                        return_diagnostics=True,
                    )
                    fold_bounds[k] = {
                        "lower": lo,
                        "upper": hi,
                        **diagnostics,
                    }
                joint_set_folds.append({
                    "fold": fold,
                    "weight": float(eval_mask.sum() / eligible.sum()),
                    "train_n": int(train_mask.sum()),
                    "eval_n": int(eval_mask.sum()),
                    "moment_rank": int(keep_z.sum()),
                    "bridge_dim": int(phi_w.shape[1]),
                    "channels": fold_bounds,
                })

        elif method == "separate_pci":
            from .models import CH_KEY
            for k in CHANNELS:
                key = CH_KEY[k]
                Wk = torch.cat([d.W["shared"].to(dev), d.W[key].to(dev)], dim=1)
                Zk = torch.cat([d.Z["shared"].to(dev), d.Z[key].to(dev)], dim=1)
                encW = MeanSage(Wk.shape[1] + ctx_enc.shape[1], ENC_DIM).to(dev)
                encZ = MeanSage(Zk.shape[1] + ctx_enc.shape[1], ENC_DIM).to(dev)
                head = mlp(ENC_DIM + 3 + d_ctx, HIDDEN, 1).to(dev)
                critic = Critic(ENC_DIM + 3 + d_ctx, HIDDEN).to(dev)
                opt_h = torch.optim.AdamW(
                    list(encW.parameters()) + list(head.parameters()),
                    lr=1e-3, weight_decay=1e-4)
                opt_f = torch.optim.AdamW(
                    list(encZ.parameters()) + list(critic.parameters()),
                    lr=5e-4, weight_decay=1e-4)

                def h_fn(a, s, p):
                    e = encW(torch.cat([Wk, ctx_enc], dim=1), edge_index, n)
                    return head(torch.cat([e, torch.stack([a, s, p], dim=1),
                                           ctx], dim=1)).squeeze(-1)

                for _ in range(train_steps(n) // 2):
                    loss_w = ((Y - h_fn(A, S, P))[tr] ** 2).mean()
                    opt_h.zero_grad(); loss_w.backward(); opt_h.step()

                for _ in range(train_steps(n)):
                    for _ in range(2):
                        ez = encZ(torch.cat([Zk, ctx_enc], dim=1), edge_index, n)
                        f = critic(torch.cat([ez, torch.stack([A, S, P], dim=1),
                                              ctx], dim=1))
                        resid = Y - h_fn(A, S, P)
                        loss_f = -(f[tr] * resid[tr].detach()).mean() \
                            + 0.5 * (f[tr] ** 2).mean()
                        opt_f.zero_grad(); loss_f.backward(); opt_f.step()
                    ez = encZ(torch.cat([Zk, ctx_enc], dim=1), edge_index, n)
                    f = critic(torch.cat([ez, torch.stack([A, S, P], dim=1),
                                          ctx], dim=1)).detach()
                    resid = Y - h_fn(A, S, P)
                    loss_h = (f[tr] * resid[tr]).mean() \
                        + 1e-2 * (resid[tr] ** 2).mean()
                    opt_h.zero_grad(); loss_h.backward(); opt_h.step()
                with torch.no_grad():
                    con = _contrasts(h_fn, A, S, P, Ss, Ps)
                    plugin[k][eval_mask] = _np(con[k])[eval_mask]

        elif method == "attn_gnn":
            X = torch.cat([torch.stack([A, S, P], dim=1), ctx], dim=1)
            enc = AttnSage(X.shape[1], 2 * ENC_DIM).to(dev)
            head = mlp(2 * ENC_DIM + 3 + d_ctx, HIDDEN, 1).to(dev)
            opt = torch.optim.AdamW(list(enc.parameters()) + list(head.parameters()),
                                    lr=1e-3, weight_decay=1e-4)

            def h_fn(a, s, p):
                dd = torch.stack([a, s, p], dim=1)
                e = enc(torch.cat([dd, ctx], dim=1), edge_index, n)
                return head(torch.cat([e, dd, ctx], dim=1)).squeeze(-1)

            for _ in range(train_steps(n) * 2):
                loss = ((Y - h_fn(A, S, P))[tr] ** 2).mean()
                opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                con = _contrasts(h_fn, A, S, P, Ss, Ps)
                for k in CHANNELS:
                    plugin[k][eval_mask] = _np(con[k])[eval_mask]

        elif method == "naive_gnn":
            X = torch.cat([torch.stack([A, S, P], dim=1), ctx], dim=1)
            enc = MeanSage(X.shape[1], 2 * ENC_DIM).to(dev)
            head = mlp(2 * ENC_DIM + 3 + d_ctx, HIDDEN, 1).to(dev)
            opt = torch.optim.AdamW(list(enc.parameters()) + list(head.parameters()),
                                    lr=1e-3, weight_decay=1e-4)

            def h_fn(a, s, p):
                dd = torch.stack([a, s, p], dim=1)
                e = enc(torch.cat([dd, ctx], dim=1), edge_index, n)
                return head(torch.cat([e, dd, ctx], dim=1)).squeeze(-1)

            for _ in range(train_steps(n) * 2):
                loss = ((Y - h_fn(A, S, P))[tr] ** 2).mean()
                opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                con = _contrasts(h_fn, A, S, P, Ss, Ps)
                for k in CHANNELS:
                    plugin[k][eval_mask] = _np(con[k])[eval_mask]

        elif method == "oracle":
            comm_1hot = torch.nn.functional.one_hot(
                d.community.to(dev), num_classes=int(d.community.max()) + 1).float()
            U = torch.cat([d.latents["U0"].to(dev), d.latents["UD"].to(dev),
                           d.latents["USbar"].to(dev).unsqueeze(1),
                           d.latents["UPbar"].to(dev).unsqueeze(1),
                           comm_1hot], dim=1)
            head = mlp(U.shape[1] + 3 + d_ctx, 2 * HIDDEN, 1, layers=3).to(dev)
            opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-4)

            def h_fn(a, s, p):
                dd = torch.stack([a, s, p], dim=1)
                return head(torch.cat([U, dd, ctx], dim=1)).squeeze(-1)

            for _ in range(train_steps(n) * 2):
                loss = ((Y - h_fn(A, S, P))[tr] ** 2).mean()
                opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                con = _contrasts(h_fn, A, S, P, Ss, Ps)
                for k in CHANNELS:
                    plugin[k][eval_mask] = _np(con[k])[eval_mask]
        else:
            raise ValueError(method)

    name = {"joint_pci": "Joint-PCI", "separate_pci": "Separate-PCI",
            "naive_gnn": "Naive-Joint-GNN", "attn_gnn": "GITE-3E (adapted)",
            "oracle": "Oracle-U"}[method]
    out = _finish(name, plugin, t0)
    if method == "joint_pci":
        projections = {}
        for k in CHANNELS:
            lo = sum(f["weight"] * f["channels"][k]["lower"]
                     for f in joint_set_folds)
            hi = sum(f["weight"] * f["channels"][k]["upper"]
                     for f in joint_set_folds)
            projections[k] = {
                "marginal_projection": [float(lo), float(hi)],
                "width": float(hi - lo),
            }
        out["joint_sensitivity_set"] = {
            "method": "Joint-PCI-Set (adapted)",
            "set_schema": "eval_target_v2_primal_dual",
            "program": "single_joint_moment_constraint",
            "eps_multiplier": 1.5,
            "bridge_radius": 25.0,
            "aggregation": "fold-weighted_minkowski_projection",
            "channels": projections,
            "folds": joint_set_folds,
        }
    return out
