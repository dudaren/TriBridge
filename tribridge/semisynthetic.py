"""Semi-synthetic designs: a fixed real graph with real-feature latent
states and the same synthetic causal layer as the reference DGP.

Following the protocol, the real adjacency is kept, node features are
reduced to withheld latent factors that play the roles of the shared and
channel-local states, communities come from Louvain partitions of the
real graph, and behavior, treatment, exposures, outcomes, proxies, and
ground truth are generated exactly as in the synthetic reference design.
The graph and latent states are fixed across seeds. Seeds vary only the
stochastic parts of the causal layer.
"""

import json
import pathlib

import networkx as nx
import numpy as np
from scipy.sparse import csr_matrix, load_npz
from sklearn.decomposition import TruncatedSVD


def _neighbor_mean(edge_index, x, n):
    src, dst = edge_index
    agg = np.zeros(n); deg = np.zeros(n)
    np.add.at(agg, dst, x[src])
    np.add.at(deg, dst, 1.0)
    out = np.zeros(n)
    nz = deg > 0
    out[nz] = agg[nz] / deg[nz]
    return out


def _delocalize(x, edge_index, n):
    """Shrunk graph high-pass: v = x - rho * nbrmean(x), with rho chosen by
    bisection so corr(v_i, nbrmean(v)_i) = 0. Channel-local states must not
    carry the spatially shared component of a homophilous feature, otherwise
    own-node selection states correlate with the neighborhood outcome fields
    and open a confounding path no proxy block covers (the model puts shared
    structure in U0, not in the local states)."""
    xb = _neighbor_mean(edge_index, x, n)

    def c(rho):
        v = x - rho * xb
        vb = _neighbor_mean(edge_index, v, n)
        return np.corrcoef(v, vb)[0, 1]

    lo, hi = 0.0, 1.0
    if c(0.0) <= 0:
        rho = 0.0
    else:
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            if c(mid) > 0:
                lo = mid
            else:
                hi = mid
        rho = 0.5 * (lo + hi)
    v = x - rho * xb
    return (v - v.mean()) / v.std()

DATA = pathlib.Path(__file__).parent.parent / "data"

SOURCES = {
    "lastfm": {
        "edges": DATA / "lasftm_asia" / "lastfm_asia_edges.csv",
        "features": DATA / "lasftm_asia" / "lastfm_asia_features.json",
        "format": "musae",
    },
    "twitch": {
        "edges": DATA / "twitch" / "ENGB" / "musae_ENGB_edges.csv",
        "features": DATA / "twitch" / "ENGB" / "musae_ENGB_features.json",
        "format": "musae",
    },
    "blogcatalog": {
        "edges": DATA / "blogcatalog.attr" / "edgelist.txt",
        "features": DATA / "blogcatalog.attr" / "attrs.npz",
        "format": "attributed_graph",
    },
    "flickr": {
        "edges": DATA / "flickr.attr" / "edgelist.txt",
        "features": DATA / "flickr.attr" / "attrs.npz",
        "format": "attributed_graph",
    },
}

_cache = {}


def load_real_graph(name: str):
    """Edge index, Louvain communities, and eight latent dimensions from
    a truncated SVD of the sparse indicator features. Deterministic."""
    if name in _cache:
        return _cache[name]
    src = SOURCES[name]
    if src["format"] == "musae":
        edges = np.loadtxt(src["edges"], delimiter=",", skiprows=1, dtype=int)
        n = int(edges.max()) + 1
        feats = json.loads(src["features"].read_text())
        rows, cols = [], []
        for node, items in feats.items():
            for it in items:
                rows.append(int(node)); cols.append(int(it))
        X = csr_matrix((np.ones(len(rows)), (rows, cols)),
                       shape=(n, max(cols) + 1))
    else:
        # PyG AttributedGraphDataset release.  Its edge list contains both
        # directions; NetworkX below removes those duplicates before the
        # fixed graph is converted back to a bidirectional edge index.
        edges = np.loadtxt(src["edges"], dtype=int)
        X = load_npz(src["features"]).tocsr()
        n = X.shape[0]
        if edges.min() < 0 or edges.max() >= n:
            raise ValueError(f"{name}: edge endpoint outside 0..{n - 1}")
    svd = TruncatedSVD(n_components=8, random_state=0)
    Z = svd.fit_transform(X)
    Z = (Z - Z.mean(0)) / (Z.std(0) + 1e-8)

    G = nx.Graph()
    G.add_nodes_from(range(n))
    G.add_edges_from(map(tuple, edges))
    G.remove_edges_from(nx.selfloop_edges(G))
    comms = nx.community.louvain_communities(G, seed=0, resolution=1.0)
    comms = [c for c in comms if len(c) >= 20]
    comm = np.full(n, -1, dtype=int)
    for idx, c in enumerate(comms):
        for v in c:
            comm[v] = idx
    # nodes in tiny communities join their most connected large community
    for v in np.where(comm < 0)[0]:
        nb = [comm[u] for u in G.neighbors(v) if comm[u] >= 0]
        comm[v] = np.bincount(nb).argmax() if nb else 0

    und = np.array([[u, v] for u, v in G.edges()]).T
    edge_index = np.concatenate([und, und[::-1]], axis=1)
    # shared state keeps its real spatial structure (proxied by the shared
    # block), channel-local states are de-homophilized per column
    local = {name: np.column_stack([
        _delocalize(Z[:, c0 + j], edge_index, n) for j in range(2)])
        for name, c0 in (("UD", 2), ("US", 4), ("UP", 6))}
    out = {
        "edge_index": edge_index, "n": n, "comm": comm,
        "U0": Z[:, 0:2], "UD": local["UD"],
        "US": local["US"], "UP": local["UP"],
        "stats": {
            "n": n, "m_undirected": und.shape[1],
            "mean_degree": 2 * und.shape[1] / n,
            "feature_dim": X.shape[1],
            "feature_nnz": X.nnz,
            "num_communities": int(comm.max()) + 1,
        },
    }
    _cache[name] = out
    return out
