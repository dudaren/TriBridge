"""Largest absolute correlation between coordinates of different latent blocks
on the eligible nodes, per design (seed 1000 for the synthetic draw). Blocks as
in tribridge/dgp.py and Section 3.3 of the paper: U^0 = (u, community center,
neighborhood mean of u), since U_i^0 collects the shared states of unit i and
of its neighbors, U_D^loc = own U^D, U_S^loc and U_P^loc = neighborhood means
of U^S and U^P. (Until 2026-12-02 the U^0 block left out the neighborhood
mean of u, which gave 0.30 and 0.36 instead of 0.42 and 0.42.) The semi-synthetic
designs take u, U^D, U^S, U^P from real profile factors, so the blocks can be
correlated, while the synthetic design draws them independently.
Writes outputs/cr_aggregate/latent_corr.json."""
import json, os, pathlib, sys
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
import numpy as np
from tribridge.dgp import _sbm_graph, _neighbor_mean
from tribridge.semisynthetic import load_real_graph
out = {}
for ds in ("synthetic", "lastfm", "twitch"):
    if ds == "synthetic":   # same draw order as dgp.generate
        rng = np.random.default_rng(1000); n = 2000
        edge_index, comm = _sbm_graph(rng, n, num_comm=10); K = comm.max() + 1
        center = rng.normal(scale=0.8, size=(K, 2)); U0 = center[comm] + rng.normal(size=(n, 2))
        UD = rng.normal(size=(n, 2)); US = rng.normal(size=(n, 2)); UP = rng.normal(size=(n, 2))
    else:
        r = load_real_graph(ds); edge_index, comm, n = r["edge_index"], r["comm"], r["n"]; K = comm.max() + 1
        U0, UD, US, UP = r["U0"], r["UD"], r["US"], r["UP"]
        center = np.stack([U0[comm == c].mean(0) for c in range(K)])
    m = lambda x: _neighbor_mean(edge_index, x, n)
    deg = m(US[:, 0])[1]; e = deg > 0
    blocks = {"U0": [U0[:, 0], U0[:, 1], center[comm, 0], center[comm, 1], m(U0[:, 0])[0], m(U0[:, 1])[0]],
              "UD": [UD[:, 0], UD[:, 1]],
              "US": [m(US[:, 0])[0], m(US[:, 1])[0]], "UP": [m(UP[:, 0])[0], m(UP[:, 1])[0]]}
    cols = [(b, j, np.asarray(x, float)[e]) for b, xs in blocks.items() for j, x in enumerate(xs)]
    best = (0.0, None)
    for (b1, j1, x1), (b2, j2, x2) in ((a, c) for i, a in enumerate(cols) for c in cols[i + 1:]):
        if b1 == b2: continue
        r_ = float(np.corrcoef(x1, x2)[0, 1])
        if abs(r_) > best[0]: best = (abs(r_), [b1, j1, b2, j2, r_])
    out[ds] = {"max_abs_corr_between_blocks": best[0], "pair": best[1], "n_eligible": int(e.sum())}
    print(ds, round(best[0], 3), best[1])
(ROOT / "outputs/cr_aggregate/latent_corr.json").write_text(json.dumps(out, indent=1))
