"""Camera-ready data wrappers: the frozen generator plus two analysis-time
stress regimes that leave the frozen generator untouched.

invalid_peer_proxy  Z^P column 0 enters the outcome directly,
                    Y += 0.25 * tanh(standardized Z^P_0), so Assumption 3 fails
                    for the peer block. The added term does not depend on any
                    exposure, so every ground-truth contrast is unchanged.
mapping_weighted    the analysis receives a wrong lagged-peer exposure, the
                    neighbor mean weighted by 1 + neighbor degree. Only P is
                    replaced. Direct and spillover truths hold the whole lagged
                    behavior field fixed and are unchanged. The peer contrast of
                    the wrong exposure is a different target and is not scored.
"""
import copy
import numpy as np
import torch
from tribridge.dgp import REGIMES, generate

STRESS = {"invalid_peer_proxy": "reference", "mapping_weighted": "reference"}
ALL_REGIMES = list(REGIMES) + list(STRESS)
SCORED = {"mapping_weighted": ("direct", "spillover")}


def make(seed, regime, n=2000, dataset="synthetic", num_comm=10):
    base = STRESS.get(regime, regime)
    data = generate(seed, base, n=n, dataset=dataset, num_comm=num_comm)
    if regime == "invalid_peer_proxy":
        data = copy.deepcopy(data)
        z = data.Z["P"][:, 0].numpy().astype(np.float64)
        v = 0.25 * np.tanh((z - z.mean()) / (z.std() + 1e-8))
        data.outcome = torch.as_tensor(data.outcome.numpy().astype(np.float64) + v, dtype=torch.float32)
    elif regime == "mapping_weighted":
        data = copy.deepcopy(data)
        src, dst = data.edge_index.numpy()
        nn = data.outcome.shape[0]
        B = data.lagged_behavior.numpy().astype(np.float64)
        b = (B - B.mean()) / B.std()
        deg = np.bincount(dst, minlength=nn).astype(np.float64)
        w = 1.0 + deg[src]
        num = np.zeros(nn); den = np.zeros(nn)
        np.add.at(num, dst, w * b[src]); np.add.at(den, dst, w)
        ps = np.where(den > 0, num / np.where(den > 0, den, 1.0), 0.0)
        data.P = torch.as_tensor(ps, dtype=torch.float32)
    return data
