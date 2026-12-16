"""Insurance case study: design-based benchmarks, an instrumented peer
benchmark, and the full TriBridge run on audited proxy blocks.

Own treatment and first-round neighborhood treatment are randomized, so
within-village regressions with village-clustered errors identify those
two channels by design. The first-round default option was randomized
independently and shifted what contacts did without changing what they
knew, so the contact share assigned a buy default instruments the
observational peer exposure. TriBridge runs on the same frame with the
audited attitudinal proxy blocks and its prespecified gate thresholds.
"""

import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))

from tribridge.seed_utils import set_seed, get_device  # noqa: E402
from tribridge.casestudy import load_case_study  # noqa: E402
from tribridge.estimator import TriBridgeRunner  # noqa: E402
from tribridge.dgp import DELTA_S, DELTA_P_SD  # noqa: E402


def _cluster_cov(X, resid, cluster, XtX_inv):
    meat = np.zeros((X.shape[1], X.shape[1]))
    for c in np.unique(cluster):
        m = cluster == c
        u = X[m].T @ resid[m]
        meat += np.outer(u, u)
    return XtX_inv @ meat @ XtX_inv


def cluster_ols(y, X, cluster, add_const=True):
    if add_const:
        X = np.column_stack([np.ones(len(y)), X])
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    V = _cluster_cov(X, y - X @ beta, cluster, XtX_inv)
    return beta, np.sqrt(np.maximum(np.diag(V), 0))


def cluster_2sls(y, D, Zinst, W, cluster):
    """One endogenous regressor D, one instrument Zinst, exogenous W."""
    ones = np.ones((len(y), 1))
    X1 = np.column_stack([ones, Zinst, W])          # first stage
    XtX_inv = np.linalg.pinv(X1.T @ X1)
    g = XtX_inv @ (X1.T @ D)
    Dhat = X1 @ g
    V1 = _cluster_cov(X1, D - Dhat, cluster, XtX_inv)
    F = (g[1] / max(np.sqrt(max(V1[1, 1], 0)), 1e-12)) ** 2

    X2 = np.column_stack([ones, Dhat, W])           # second stage
    X2tX2_inv = np.linalg.pinv(X2.T @ X2)
    beta = X2tX2_inv @ (X2.T @ y)
    Xact = np.column_stack([ones, D, W])
    V2 = _cluster_cov(X2, y - Xact @ beta, cluster, X2tX2_inv)
    return beta[1], float(np.sqrt(max(V2[1, 1], 0))), float(F), float(g[1])


def demean_by(v, group):
    out = np.asarray(v, float).copy()
    for g in np.unique(group):
        m = group == g
        out[m] -= out[m].mean()
    return out


def main():
    set_seed(2027)
    device = get_device()
    data, fr = load_case_study()
    f = fr["focal"]
    vill = fr["village"][f]
    y, a = fr["takeup"][f], fr["intensive"][f]
    s, p, ziv = fr["S"][f], fr["P"][f], fr["Zdefault"][f]
    demo = fr["demo"][f]

    yd, ad, sd_, pd_, zd = (demean_by(v, vill) for v in (y, a, s, p, ziv))
    dd = np.column_stack([demean_by(demo[:, j], vill)
                          for j in range(demo.shape[1])])

    beta, se = cluster_ols(yd, np.column_stack([ad, sd_, pd_]), vill)
    dP = DELTA_P_SD * p.std()
    iv_b, iv_se, iv_F, iv_first = cluster_2sls(
        yd, pd_, zd, np.column_stack([ad, sd_, dd]), vill)

    design = {
        "n_focal": int(f.sum()),
        "direct_pp": {"est": float(beta[1]), "se": float(se[1])},
        "spillover_per_share": {"est": float(beta[2]), "se": float(se[2])},
        "spillover_shift": {"est": float(DELTA_S * beta[2]),
                            "se": float(DELTA_S * se[2]),
                            "delta": DELTA_S},
        "peer_ols_per_share": {"est": float(beta[3]), "se": float(se[3])},
        "peer_ols_shift": {"est": float(dP * beta[3]),
                           "se": float(dP * se[3])},
        "peer_iv_per_share": {"est": iv_b, "se": iv_se,
                              "first_stage_F": iv_F,
                              "first_stage_coef": iv_first},
        "peer_iv_shift": {"est": float(dP * iv_b), "se": float(dP * iv_se),
                          "delta_p": float(dP)},
    }

    # published design check: second-round disclosure of contacts' decisions
    # was randomized, so it identifies the decision-copying channel directly
    info = 1.0 - fr["info_none"][f]
    b_i, se_i = cluster_ols(
        yd, np.column_stack([demean_by(info, vill), ad, sd_, dd]), vill)
    design["info_disclosure"] = {"est": float(b_i[1]), "se": float(se_i[1]),
                                 "treated_share": float(info.mean())}

    gate = json.loads((pathlib.Path("outputs") /
                       "gate_thresholds_twitch.json").read_text())
    result = TriBridgeRunner(data, device, gate_thresholds=gate).run()
    out = {
        "graph_stats": data.graph_stats,
        "design_based": design,
        "tribridge": {k: {kk: vv for kk, vv in ch.items()
                          if kk != "hac_shells"}
                      for k, ch in result["channels"].items()},
        "gate_source": "frozen Twitch thresholds (prespecified)",
        "runtime_s": result["runtime_s"],
    }
    outdir = pathlib.Path("outputs/case_study")
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "case_study_results.json").write_text(json.dumps(out, indent=1))

    print(json.dumps(design, indent=1))
    for k, ch in result["channels"].items():
        line = f"{k:10s} est={ch['estimate']:+.4f} status={ch['status']}"
        if "se" in ch:
            line += f" se={ch['se']:.4f}"
        if "sensitivity_set" in ch:
            lo, hi = ch["sensitivity_set"]
            line += f" set=[{lo:+.3f},{hi:+.3f}]"
        print(line)


if __name__ == "__main__":
    main()
