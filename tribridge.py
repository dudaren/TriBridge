"""TriBridge for direct, spillover and lagged peer effects on a network."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn


@dataclass
class NetworkCausalData:
    """CPU tensors in the same node order.

    Provide both directions for each edge, an integer community label and
    a Boolean eligibility flag per node. Use float32 for the remaining data.
    W and Z each contain shared, D, S and P proxy blocks of shape (n, 4).
    Restrict encoder_context to context columns safe for message passing.
    In particular, do not pass a node's lagged behavior to its neighbors.
    """

    edge_index: torch.Tensor       # (2, m), int64
    community: torch.Tensor        # (n,)
    eligible: torch.Tensor         # (n,)
    context: torch.Tensor          # (n, d)
    encoder_context: tuple[int, ...]
    W: dict[str, torch.Tensor]
    Z: dict[str, torch.Tensor]
    treatment: torch.Tensor        # binary treatment, (n,)
    S: torch.Tensor                # treated share among neighbors, (n,)
    P: torch.Tensor                # mean lagged peer behavior, (n,)
    outcome: torch.Tensor          # (n,)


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


def _fit_fold(data, train, fold, steps, device):
    """Train shared and channel-specific encoders, bridges and critics."""
    edge = data.edge_index.to(device)
    ctx = data.context.to(device)
    safe_ctx = ctx[:, list(data.encoder_context)]
    A, S, P, Y = (x.to(device) for x in (data.treatment, data.S, data.P, data.outcome))
    full = torch.stack([A, S, P], dim=1)
    other = {
        "direct": torch.stack([S, P], dim=1),
        "spillover": torch.stack([A, P], dim=1),
        "peer": torch.stack([A, S], dim=1),
    }
    tr = torch.as_tensor(train, device=device)
    torch.manual_seed(fold)
    encoders = nn.ModuleDict({
        f"{role}_{block}": MeanSage(4 + safe_ctx.shape[1], 8)
        for role in ("W", "Z") for block in ("shared", "D", "S", "P")
    }).to(device)
    bridges = {k: ChannelBridge(8, 8, ctx.shape[1]).to(device) for k in CHANNELS}
    critics = {k: Critic(19 + ctx.shape[1]).to(device) for k in CHANNELS}

    def encode(role, block):
        proxies = data.W if role == "W" else data.Z
        x = torch.cat([proxies[block].to(device), safe_ctx], dim=1)
        return encoders[f"{role}_{block}"](x, edge, len(Y))

    def pair(role, k):
        return encode(role, "shared"), encode(role, CH_KEY[k])

    def residual(k, w):
        return Y - bridges[k].h(*w, full, ctx) - bridges[k].b(other[k], ctx)

    def critic(k, z):
        return critics[k](torch.cat([*z, full, ctx], dim=1))

    params = list(encoders.parameters()) + [p for k in CHANNELS for p in bridges[k].parameters()]
    opt_h = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-4)
    opt_f = torch.optim.AdamW(
        [p for k in CHANNELS for p in critics[k].parameters()], lr=5e-4, weight_decay=1e-4
    )

    def update_bridge(loss):
        opt_h.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(params, 5.0)
        opt_h.step()

    # Warm start by least squares, then alternate critic and bridge updates.
    for _ in range(steps // 2):
        loss = 0.0
        for k in CHANNELS:
            pred = bridges[k].h(*pair("W", k), full, ctx) + bridges[k].b(other[k], ctx)
            loss = loss + ((Y - pred)[tr] ** 2).mean()
        update_bridge(loss)

    for _ in range(steps):
        for k in CHANNELS:
            for _ in range(2):
                f = critic(k, pair("Z", k))[tr]
                r = residual(k, pair("W", k))[tr].detach()
                loss_f = -(f * r).mean() + 0.5 * (f ** 2).mean()
                opt_f.zero_grad()
                loss_f.backward()
                opt_f.step()
            r = residual(k, pair("W", k))[tr]
            f = critic(k, pair("Z", k))[tr].detach()
            update_bridge((f * r).mean() + 1e-2 * (r ** 2).mean())

    features = {}
    with torch.no_grad():
        for k in CHANNELS:
            w, z = pair("W", k), pair("Z", k)
            features[k] = (
                [v.cpu().numpy() for v in (*w, *z, full, ctx, other[k])],
                residual(k, w).cpu(),
                critic(k, z).cpu(),
            )
    return features


def _basis(x, train, exposures):
    """Fit the quadratic basis on training nodes, then reuse it on held-out nodes."""
    mu, sd = x[train].mean(0), x[train].std(0) + 1e-8

    def transform(values):
        z = (values - mu) / sd
        interactions = [z[:, i] * z[:, j] for i in exposures for j in exposures if i < j]
        return np.column_stack([np.ones(len(z)), z, z ** 2, *interactions])

    return transform


def _local_proxy(shared, local, nuisance, train):
    x = np.column_stack([nuisance, shared[train]])
    y = local[train]
    gram = x.T @ x / len(x) + 1e-4 * np.eye(x.shape[1])
    residual = y - x @ np.linalg.solve(gram, x.T @ y / len(x))
    return residual / (residual.std(0) + 1e-8)


def _score(features, channel, y, shift, community, train, test):
    """Estimate the primal and dual coefficients and score held-out nodes."""
    (ws, wl, zs, zl, full, ctx, other), resid, critic = features
    w = np.column_stack([ws, wl, full, ctx])
    z = np.column_stack([zs, zl, full, ctx])
    nuisance = np.column_stack([other, ctx])
    first = ws.shape[1] + wl.shape[1]
    cols = range(first, first + 3)
    bw, bz = _basis(w, train, cols), _basis(z, train, cols)
    bn = _basis(nuisance, train, (0, 1))
    hi, lo = w.copy(), w.copy()
    j = first + CHANNELS.index(channel)
    hi[:, j] = shift
    if channel == "direct":
        lo[:, j] = 0.0
    contrast = (bw(hi[train]) - bw(lo[train])).mean(0)
    held_contrast = bw(hi[test]) - bw(lo[test])

    # Partial out the other exposures and context using training coefficients.
    B, B_test = bn(nuisance[train]), bn(nuisance[test])
    n = len(B)
    gram = B.T @ B / n + 1e-4 * np.eye(B.shape[1])

    def partial(x_train, x_test):
        coef = np.linalg.solve(gram, B.T @ x_train / n)
        return x_train - B @ coef, x_test - B_test @ coef

    W, W_test = partial(bw(w[train]), bw(w[test]))
    Z, Z_test = partial(bz(z[train]), bz(z[test]))
    Y, Y_test = partial(y[train, None], y[test, None])
    Y, Y_test = Y.ravel(), Y_test.ravel()
    u, s, vt = np.linalg.svd(Z, full_matrices=False)
    keep = s > 1e-6 * s.max()
    if not keep.any():
        raise ValueError("The training fold has no usable proxy directions.")
    whitened = u[:, keep]
    T = whitened.T @ W / n
    r = whitened.T @ Y / n
    ridge = 1e-2 * np.linalg.svd(T, compute_uv=False)[0] ** 2
    if ridge == 0:
        raise ValueError("The training fold has a degenerate moment operator.")
    beta = np.linalg.solve(T.T @ T + ridge * np.eye(T.shape[1]), T.T @ r)
    dual = np.linalg.solve(T @ T.T + ridge * np.eye(T.shape[0]), T @ contrast)
    q = (Z_test @ vt.T[:, keep] / s[keep]) @ dual
    score = held_contrast @ beta + q * (Y_test - W_test @ beta)

    # Diagnostics for the channel-specific strength gate.
    local_w = _local_proxy(ws, wl, B, train)
    local_z = _local_proxy(zs, zl, B, train)
    strength = np.linalg.svd(local_z.T @ local_w / n, compute_uv=False)[0]
    fc = critic[test] - critic[test].mean()
    rc = resid[test] - resid[test].mean()
    moment = (fc * rc).mean().abs() / (fc.std() * rc.std() + 1e-8)
    free = np.linalg.lstsq(T.T, contrast, rcond=None)[0]
    lam = np.linalg.norm(free) / ((np.linalg.norm(contrast) + 1e-12) * np.sqrt(n))
    diagnostics = dict(local_strength=float(strength), moment=float(moment), lam=float(lam))

    # For weak channels, retain community sums of the residual moments.
    labels, groups = np.unique(community[train], return_inverse=True)
    sums = np.zeros((len(labels), whitened.shape[1]))
    np.add.at(sums, groups, whitened * (Y - W @ beta)[:, None])
    return score, diagnostics, (T, r, held_contrast.mean(0), sums, n)


def _interval(T, r, a, sums, n, bound=25.0):
    """Project ||T b - r|| <= epsilon, ||b|| <= bound onto the held-out contrast."""
    u, singular, vt = np.linalg.svd(T, full_matrices=True)
    m, p = T.shape
    rank = min(m, p)
    sig, rho = np.zeros(p), np.zeros(p)
    sig[:rank] = singular
    rotated = u.T @ r
    rho[:rank] = rotated[:rank]
    tail = float(np.sum(rotated[rank:] ** 2))

    def bisect(low, high, iterations, exceeds):
        # All multipliers are positive, so bisect on the log scale.
        for _ in range(iterations):
            mid = (low + high) / 2
            if exceeds(np.exp(mid)):
                low = mid
            else:
                high = mid
        return np.exp(high)

    def residual_sq(b):
        return float(np.sum((sig * b - rho) ** 2))

    def regularized(mu):
        return sig * rho / (sig ** 2 + mu)

    nz = sig > 1e-12 * max(sig.max(), 1e-300)
    best = np.zeros_like(rho)
    best[nz] = rho[nz] / sig[nz]
    if np.linalg.norm(best) > bound:
        best = regularized(bisect(-80, 80, 200, lambda t: np.linalg.norm(regularized(t)) > bound))

    # Add a Rademacher tolerance based on community-level residuals.
    groups = len(sums)
    if groups <= 12:
        signs = 2.0 * ((np.arange(2 ** groups)[:, None] >> np.arange(groups)) & 1) - 1
    else:
        signs = np.random.default_rng(271828).choice([-1.0, 1.0], size=(999, groups))
    radii = np.linalg.norm(signs @ sums, axis=1) / n
    eps = np.sqrt(residual_sq(best) + tail) + np.quantile(radii, 0.95, method="higher")
    target = eps ** 2 - tail

    def minimum(c):
        def primal(lam):
            num = 2 * lam * sig * rho - c
            den = 2 * lam * sig ** 2

            def candidate(mu):
                return num / (den + 2 * mu)

            if np.linalg.norm(candidate(np.exp(-90))) <= bound:
                return candidate(np.exp(-90))
            mu = bisect(-90, 60, 120, lambda t: np.linalg.norm(candidate(t)) > bound)
            return candidate(mu)

        b = -c * bound / (np.linalg.norm(c) + 1e-300)
        if residual_sq(b) > target:
            b = primal(bisect(-60, 80, 140, lambda t: residual_sq(primal(t)) > target))
        return float(c @ b)

    direction = vt @ a
    return minimum(direction), -minimum(-direction)


def estimate(data: NetworkCausalData, *, gate_thresholds, num_folds=5, steps=300, device="cpu"):
    """Cross-fit three effects using a one-hop buffer around held-out nodes.

    Supply the minimum local_strength and maximum moment in gate_thresholds.
    An optional lam caps the normalized dual norm. Thresholds can be common
    to all channels or keyed by direct, spillover and peer.
    """
    community = data.community.numpy()
    eligible = data.eligible.numpy()
    n = len(community)
    if eligible.dtype != np.bool_ or eligible.shape != (n,):
        raise ValueError("eligible must be a Boolean vector, one entry per node.")
    if steps < 1 or not 2 <= num_folds <= len(np.unique(community)):
        raise ValueError("Use positive steps and at least one community per fold.")
    if not eligible.any() or not len(data.encoder_context):
        raise ValueError("Provide eligible nodes and safe encoder context columns.")
    src, dst = data.edge_index.numpy()
    folds = np.unique(community, return_inverse=True)[1] % num_folds
    S, P = data.S.numpy(), data.P.numpy()
    peer = P[eligible]
    shifts = {
        "direct": 1.0,
        "spillover": np.clip(S + 0.10, 0.0, 1.0),
        "peer": np.clip(P + 0.25 * peer.std(), peer.min(), peer.max()),
    }
    scores = {k: np.zeros(n) for k in CHANNELS}
    systems = {k: [] for k in CHANNELS}
    checks = {k: [] for k in CHANNELS}
    for fold in range(num_folds):
        test = (folds == fold) & eligible
        train = eligible & ~test
        train[dst[test[src]]] = False
        if min(train.sum(), test.sum()) < 2:
            raise ValueError(f"Fold {fold} needs at least two held-out and two buffered training nodes.")
        features = _fit_fold(data, train, fold, steps, device)
        for k in CHANNELS:
            score, diag, system = _score(
                features[k], k, data.outcome.numpy(), shifts[k], community, train, test
            )
            scores[k][test] = score
            checks[k].append(diag)
            systems[k].append((float(test.sum() / eligible.sum()), system))

    channels = {}
    for k in CHANNELS:
        gate = {key: float(np.mean([v[key] for v in checks[k]])) for key in checks[k][0]}
        thresholds = gate_thresholds.get(k, gate_thresholds)
        strong = (gate["local_strength"] >= thresholds["local_strength"]
                  and gate["moment"] <= thresholds["moment"]
                  and gate["lam"] <= thresholds.get("lam", 1e9))
        if strong:
            point = float(scores[k][eligible].mean())
            channels[k] = dict(status="STRONG_POINT", gate=gate, estimate=point)
        else:
            interval = np.zeros(2)
            for weight, system in systems[k]:
                interval += weight * np.asarray(_interval(*system))
            channels[k] = dict(status="WEAK_SET", gate=gate, sensitivity_set=interval.tolist())
    return channels
