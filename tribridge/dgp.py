"""Synthetic DGP for TriBridge experiments.

Implements a scaled-down version of the spec in TriBridge_Experiments_CN_V4.md:
SBM graph with Dirichlet community sizes, shared latent U0 plus channel-local
latents UD / US / UP, shared and channel-specific outcome- and
treatment-inducing proxy blocks, lagged behavior B^-, current treatment A,
exposures S (neighbor treated share) and P (neighbor mean standardized lagged
behavior), and an additive-in-effects outcome model with interactions,
community shocks, and locally correlated network noise.

Ground-truth channel effects are computed analytically on the same retained
population and with the same support-preserving clipped shifts used by every
estimator (noise terms are additive so they cancel in the contrast).
"""

from dataclasses import dataclass, field

import numpy as np
import torch

PROXY_DIM = 4
DELTA_S = 0.10          # neighbor treated-share shift
DELTA_P_SD = 0.25       # lagged peer-behavior shift, in sd units of P


@dataclass
class RegimeConfig:
    name: str = "reference"
    peer_noise: float = 0.25    # noise sd multiplier on WP/ZP blocks
    peer_rank1: bool = False    # collapse WP/ZP feature map to rank 1
    peer_missing: bool = False  # replace WP/ZP with independent noise
    spillover_missing: bool = False  # replace WS/ZS with independent noise
    uncovered_shared: bool = False   # latent V enters A, B and Y, in no proxy block


REGIMES = {
    "reference": RegimeConfig("reference", peer_noise=0.25),
    "peer_medium": RegimeConfig("peer_medium", peer_noise=1.0),
    "peer_weak": RegimeConfig("peer_weak", peer_noise=4.0, peer_rank1=True),
    "peer_missing": RegimeConfig("peer_missing", peer_missing=True),
    # rebuttal stress regimes (2026-09-30): two blocks broken at once, and an
    # uncovered cross-channel latent that no proxy block covers
    "spillover_peer_missing": RegimeConfig("spillover_peer_missing",
                                           peer_missing=True,
                                           spillover_missing=True),
    "uncovered_shared": RegimeConfig("uncovered_shared", peer_noise=0.25,
                                     uncovered_shared=True),
}


@dataclass
class NetworkCausalData:
    edge_index: torch.Tensor          # [2, m], undirected (both directions)
    context: torch.Tensor             # C, own lagged behavior, and on real
                                      # graphs log degree: [n, 3] or [n, 4]
    encoder_context: tuple = ()       # context columns a graph encoder may
                                      # see (excludes own lagged behavior)
    W: dict = field(default_factory=dict)   # blocks: shared, D, S, P
    Z: dict = field(default_factory=dict)
    lagged_behavior: torch.Tensor = None    # B^- [n]
    treatment: torch.Tensor = None          # A [n]
    S: torch.Tensor = None
    P: torch.Tensor = None
    outcome: torch.Tensor = None
    eligible: torch.Tensor = None           # degree >= 1
    community: torch.Tensor = None
    latents: dict = field(default_factory=dict)
    truth: dict = field(default_factory=dict)
    shift_info: dict = field(default_factory=dict)
    graph_stats: dict = field(default_factory=dict)


def _sbm_graph(rng, n, num_comm=10, mean_deg=6.0, ratio=12.0):
    # mean degree 6 and within/between ratio 12 keep radius-1 graph buffers
    # feasible at n=2000: higher degree or weaker homophily makes the buffer
    # zone swallow the training set (graph-shell growth).
    sizes = rng.dirichlet(np.full(num_comm, 5.0))
    comm = rng.choice(num_comm, size=n, p=sizes)
    n_c = np.bincount(comm, minlength=num_comm).astype(float)
    # expected degree of a node in community c: p_in*(n_c-1) + p_out*(n-n_c)
    # with p_in = ratio * p_out; solve p_out so the population mean matches.
    w = n_c / n
    denom = float(np.sum(w * (ratio * (n_c - 1) + (n - n_c))))
    p_out = mean_deg / denom
    p_in = ratio * p_out
    # sample edges blockwise via sparse Bernoulli
    rows, cols = [], []
    order = np.argsort(comm)
    for c in range(num_comm):
        idx_c = np.where(comm == c)[0]
        # within-community
        m_exp = p_in * len(idx_c) * (len(idx_c) - 1) / 2
        k = rng.poisson(m_exp)
        if k > 0 and len(idx_c) > 1:
            a = rng.choice(idx_c, size=2 * k)
            rows.append(a[:k]); cols.append(a[k:])
        # between (only to higher-index communities to avoid duplicates)
        for c2 in range(c + 1, num_comm):
            idx_c2 = np.where(comm == c2)[0]
            m_exp = p_out * len(idx_c) * len(idx_c2)
            k = rng.poisson(m_exp)
            if k > 0 and len(idx_c2) > 0:
                rows.append(rng.choice(idx_c, size=k))
                cols.append(rng.choice(idx_c2, size=k))
    rows = np.concatenate(rows); cols = np.concatenate(cols)
    keep = rows != cols
    rows, cols = rows[keep], cols[keep]
    und = np.unique(np.stack([np.minimum(rows, cols), np.maximum(rows, cols)]), axis=1)
    edge_index = np.concatenate([und, und[::-1]], axis=1)
    return edge_index, comm


def _neighbor_mean(edge_index, x, n):
    """Mean of x over 1-hop neighbors; 0 for isolated nodes."""
    src, dst = edge_index
    agg = np.zeros(n, dtype=float)
    np.add.at(agg, dst, x[src])
    deg = np.zeros(n, dtype=float)
    np.add.at(deg, dst, 1.0)
    out = np.zeros(n)
    nz = deg > 0
    out[nz] = agg[nz] / deg[nz]
    return out, deg


def _proxy_block(rng, latent2d, noise_sd, rank1=False, missing=False, n=None):
    """X = tanh(L @ G1) @ G2 + noise. Fresh independent maps per call."""
    if missing:
        return rng.normal(size=(n, PROXY_DIM))
    L = latent2d
    G1 = rng.normal(scale=1.0, size=(L.shape[1], 8))
    G2 = rng.normal(scale=1.0, size=(8, PROXY_DIM))
    if rank1:
        u = rng.normal(size=(8, 1)); v = rng.normal(size=(1, PROXY_DIM))
        G2 = u @ v
    return np.tanh(L @ G1) @ G2 + noise_sd * rng.normal(size=(L.shape[0], PROXY_DIM))


def generate(seed: int, regime: str, n: int = 2000,
             dataset: str = "synthetic",
             num_comm: int = 10) -> NetworkCausalData:
    cfg = REGIMES[regime]
    rng = np.random.default_rng(seed)
    if dataset == "synthetic":
        edge_index, comm = _sbm_graph(rng, n, num_comm=num_comm)
        num_comm = comm.max() + 1
        # ---- latent states ---------------------------------------------
        comm_center = rng.normal(scale=0.8, size=(num_comm, 2))
        U0 = comm_center[comm] + rng.normal(size=(n, 2))
        UD = rng.normal(size=(n, 2))
        US = rng.normal(size=(n, 2))
        UP = rng.normal(size=(n, 2))
    else:
        # semi-synthetic: fixed real graph, real-feature latent states,
        # identical causal layer below (seeds vary only the causal layer)
        from .semisynthetic import load_real_graph
        real = load_real_graph(dataset)
        edge_index, comm, n = real["edge_index"], real["comm"], real["n"]
        num_comm = comm.max() + 1
        U0, UD = real["U0"], real["UD"]
        US, UP = real["US"], real["UP"]
        comm_center = np.stack([U0[comm == c].mean(0)
                                for c in range(num_comm)])

    USbar, deg = _neighbor_mean(edge_index, US[:, 0], n)
    UPbar, _ = _neighbor_mean(edge_index, UP[:, 0], n)

    # ---- observed context (insufficient for confounding control) ------
    C1 = np.tanh(U0[:, 0] + 0.3 * comm_center[comm, 0]) + 0.5 * rng.normal(size=n)
    C2 = 0.5 * U0[:, 1] + 0.7 * rng.normal(size=n)

    # ---- uncovered cross-channel latent (violation regime only) --------
    # V reaches own treatment, lagged behavior and the outcome (own value
    # and neighborhood mean) and enters no proxy block. It is drawn from a
    # separate stream so every other draw matches the reference regime for
    # the same seed. Outside the regime V is identically zero and the
    # additions below are exact no-ops.
    if cfg.uncovered_shared:
        rng_v = np.random.default_rng(seed + 7919)
        V = rng_v.normal(size=n)
        Vbar, _ = _neighbor_mean(edge_index, V, n)
    else:
        V = np.zeros(n)
        Vbar = np.zeros(n)

    # ---- lagged behavior (before current treatment) -------------------
    # Peer-channel confounding runs through the neighborhood UP field:
    # B_j^- loads on UP_j[0], and the outcome loads on mean_N(UP[.,0]).
    B = np.tanh(0.6 * U0[:, 0] + 0.9 * UP[:, 0] + 0.3 * C1 + 0.5 * V) + 0.3 * rng.normal(size=n)

    # ---- proxies -------------------------------------------------------
    K_emb = comm_center[comm]
    shared_lat = np.column_stack([U0, K_emb])
    US_lat = np.column_stack([USbar, _neighbor_mean(edge_index, US[:, 1], n)[0]])
    UP_lat = np.column_stack([UPbar, _neighbor_mean(edge_index, UP[:, 1], n)[0]])
    W = {
        "shared": _proxy_block(rng, shared_lat, 0.25),
        "D": _proxy_block(rng, UD, 0.25),
        "S": _proxy_block(rng, US_lat, 0.25,
                          missing=cfg.spillover_missing, n=n),
        "P": _proxy_block(rng, UP_lat, cfg.peer_noise,
                          rank1=cfg.peer_rank1, missing=cfg.peer_missing, n=n),
    }
    Z = {
        "shared": _proxy_block(rng, shared_lat, 0.25),
        "D": _proxy_block(rng, UD, 0.25),
        "S": _proxy_block(rng, US_lat, 0.25,
                          missing=cfg.spillover_missing, n=n),
        "P": _proxy_block(rng, UP_lat, cfg.peer_noise,
                          rank1=cfg.peer_rank1, missing=cfg.peer_missing, n=n),
    }

    # ---- current treatment, calibrated to ~0.5 -----------------------
    # Own US[.,0] drives own treatment, so the neighborhood US field drives
    # S while leaving direct-channel exchangeability intact given (U0, UD, C).
    lin = 0.8 * np.tanh(U0[:, 0]) + 0.4 * C1 + 0.7 * UD[:, 0] + 0.6 * US[:, 0] + 0.6 * V
    lo, hi = -6.0, 6.0
    for _ in range(60):
        b0 = 0.5 * (lo + hi)
        if (1 / (1 + np.exp(-(b0 + lin)))).mean() > 0.5:
            hi = b0
        else:
            lo = b0
    pA = 1 / (1 + np.exp(-(b0 + lin)))
    A = (rng.uniform(size=n) < pA).astype(float)

    # ---- exposures -----------------------------------------------------
    S, _ = _neighbor_mean(edge_index, A, n)
    B_std = (B - B.mean()) / B.std()
    P, _ = _neighbor_mean(edge_index, B_std, n)

    # ---- outcome -------------------------------------------------------
    tau_D = 1.0 + 0.25 * C1
    tau_S, tau_P, tau_DS, tau_SP, tau_DP = 0.8, 0.6, 0.3, 0.2, 0.15

    def q_s(s):
        return s + 0.5 * s ** 2

    def q_p(p):
        return np.tanh(p)

    f_base = (0.8 * np.tanh(C1) + 0.6 * U0[:, 0] + 0.4 * U0[:, 1]
              + 0.5 * UD[:, 0] + 0.7 * USbar + 0.8 * UPbar
              + 0.3 * U0[:, 0] * USbar)
    shock = rng.normal(scale=0.3, size=num_comm)[comm]
    eta = rng.normal(scale=0.5, size=n)
    eta_bar, _ = _neighbor_mean(edge_index, eta, n)
    eps = 0.3 * eta_bar + np.sqrt(1 - 0.3 ** 2) * eta

    Y = (f_base + tau_D * A + tau_S * q_s(S) + tau_P * q_p(P)
         + tau_DS * A * S + tau_SP * S * P + tau_DP * A * P + shock + eps
         + 0.7 * V + 0.5 * Vbar)

    # ---- retained population and analytic truth -----------------------
    eligible = deg > 0
    S_shift = np.clip(S + DELTA_S, 0.0, 1.0)
    dp = DELTA_P_SD * P[eligible].std()
    P_shift = np.clip(P + dp, P[eligible].min(), P[eligible].max())

    r = eligible
    truth = {
        "direct": float(np.mean(tau_D[r] + tau_DS * S[r] + tau_DP * P[r])),
        "spillover": float(np.mean(tau_S * (q_s(S_shift[r]) - q_s(S[r]))
                                   + tau_DS * A[r] * (S_shift[r] - S[r])
                                   + tau_SP * P[r] * (S_shift[r] - S[r]))),
        "peer": float(np.mean(tau_P * (q_p(P_shift[r]) - q_p(P[r]))
                              + tau_SP * S[r] * (P_shift[r] - P[r])
                              + tau_DP * A[r] * (P_shift[r] - P[r]))),
    }
    shift_info = {
        "delta_s_nominal": DELTA_S,
        "delta_s_realized": float(np.mean(S_shift[r] - S[r])),
        "delta_p_nominal": dp,
        "delta_p_realized": float(np.mean(P_shift[r] - P[r])),
    }
    graph_stats = {
        "n": n, "m_undirected": edge_index.shape[1] // 2,
        "mean_degree": float(deg.mean()), "max_degree": float(deg.max()),
        "isolated_frac": float((deg == 0).mean()),
        "treat_rate": float(A.mean()),
    }

    # on real graphs the observed context also carries log degree, available
    # to every estimator alike: degree spread there is orders of magnitude
    # (exposure reliability and latent-field scale vary with it), while the
    # synthetic SBM holds degree essentially constant so the column would be
    # uninformative and the frozen synthetic design stays unchanged
    # Own lagged behavior B is available to the bridge heads but must NOT
    # reach a graph encoder: mean-aggregating B over neighbors reproduces
    # the peer exposure P up to the standardizing affine map above, which
    # would place a function of X_{iP} inside the encoded peer proxy view
    # that Assumption 3 requires to exclude it. encoder_cols records the
    # columns the encoders are allowed to see.
    ctx_cols = [C1, C2, B]
    encoder_cols = [0, 1]
    if dataset != "synthetic":
        logdeg = np.log1p(deg)
        ctx_cols.append((logdeg - logdeg.mean()) / (logdeg.std() + 1e-8))
        encoder_cols.append(3)

    t = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32)
    return NetworkCausalData(
        edge_index=torch.as_tensor(edge_index, dtype=torch.long),
        context=torch.stack([t(c) for c in ctx_cols], dim=1),
        encoder_context=tuple(encoder_cols),
        W={k: t(v) for k, v in W.items()},
        Z={k: t(v) for k, v in Z.items()},
        lagged_behavior=t(B),
        treatment=t(A), S=t(S), P=t(P), outcome=t(Y),
        eligible=torch.as_tensor(eligible),
        community=torch.as_tensor(comm, dtype=torch.long),
        latents={"U0": t(U0), "UD": t(UD), "USbar": t(USbar), "UPbar": t(UPbar)},
        truth=truth, shift_info=shift_info, graph_stats=graph_stats,
    )


def shifted_exposures(data: NetworkCausalData):
    """Support-preserving shifted S and P as tensors, matching the truth."""
    S = data.S.numpy(); P = data.P.numpy()
    r = data.eligible.numpy()
    S_shift = np.clip(S + DELTA_S, 0.0, 1.0)
    dp = DELTA_P_SD * P[r].std()
    P_shift = np.clip(P + dp, P[r].min(), P[r].max())
    return torch.as_tensor(S_shift, dtype=torch.float32), torch.as_tensor(P_shift, dtype=torch.float32)
