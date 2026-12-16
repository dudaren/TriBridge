"""Cai et al. (2015) insurance case study: full replication archive.

Loads the survey and named-contact files, reconstructs the directed
contact network, and builds the three-channel frame of Section 8. Focal
units are second-round households: own treatment is the intensive
session, neighborhood treatment is the share of first-round contacts
assigned an intensive session, and lagged peer behavior is the share of
first-round contacts who bought three days earlier.

Proxy roles come from a causal-role audit, not from feature splitting.
Own pre-treatment attitudes are outcome-inducing views: they predict the
household's own decision and are excluded from its contacts' purchases
except through the shared latent state. Contact-averaged attitudes are
exposure-inducing views: they drive what the contacts did and are
excluded from the focal outcome except through the exposures. Village
aggregates and demographics form the shared block.
"""

import pathlib

import numpy as np
import pandas as pd
import torch

from .dgp import NetworkCausalData

DATA = (pathlib.Path(__file__).parent.parent / "data" / "cai2015" /
        "dataverse_files (1)" / "Social_Networks_Insurance_Replication" /
        "Data")

# outcome-inducing attitudes (own views), exposure-inducing counterpart is
# the contact average of the same battery
ATTITUDES = ["risk_averse", "disaster_prob", "insurance_repay",
             "disaster_loss", "general_trust", "insurance_buy",
             "disaster_yes"]
DEMOGRAPHICS = ["age", "male", "educ", "agpop", "rice_inc", "literacy"]


def _z(x):
    x = np.asarray(x, dtype=float)
    m = np.nanmean(x)
    x = np.where(np.isnan(x), m, x)
    return (x - x.mean()) / (x.std() + 1e-8)


def load_case_study():
    survey = pd.read_stata(DATA / "0422survey.dta", convert_categoricals=False)
    net = pd.read_stata(DATA / "0422allinforawnet.dta",
                        convert_categoricals=False)

    survey = survey.dropna(subset=["id"]).copy()
    survey["id"] = survey["id"].astype("int64")
    survey = survey.drop_duplicates("id").reset_index(drop=True)
    idx = {v: i for i, v in enumerate(survey["id"].to_numpy())}
    n = len(survey)

    edges = net.dropna(subset=["id", "network_id"]).copy()
    edges = edges[edges["network_id"] != 99]
    src = edges["id"].astype("int64").map(idx)
    dst = edges["network_id"].astype("int64").map(idx)
    keep = src.notna() & dst.notna()
    src = src[keep].to_numpy(int)
    dst = dst[keep].to_numpy(int)
    pair = np.unique(np.stack([src, dst]), axis=1)
    src, dst = pair[0], pair[1]
    self_loop = src != dst
    src, dst = src[self_loop], dst[self_loop]

    delay = survey["delay"].to_numpy(float)
    intensive = survey["intensive"].to_numpy(float)
    default = survey["default"].to_numpy(float)
    takeup = survey["takeup_survey"].to_numpy(float)
    village = pd.factorize(survey["village"].astype(str))[0]

    first = (delay == 0).astype(float)          # round-one contacts
    # directed exposures: average over the focal unit's named contacts
    n_first = np.zeros(n)
    np.add.at(n_first, src, first[dst])
    def _contact_mean(values, restrict_first=True):
        num = np.zeros(n)
        w = first[dst] if restrict_first else np.ones(len(dst))
        np.add.at(num, src, w * np.nan_to_num(values)[dst])
        den = n_first if restrict_first else np.bincount(src, minlength=n)
        out = np.zeros(n)
        nz = den > 0
        out[nz] = num[nz] / den[nz]
        return out

    S = _contact_mean(intensive)                # randomized
    P = _contact_mean(takeup)                   # observational
    Zdefault = _contact_mean(default)           # randomized instrument for P
    Sattitude = {a: _contact_mean(survey[a].to_numpy(float))
                 for a in ATTITUDES}

    focal = (delay == 1) & (n_first > 0) & ~np.isnan(takeup)

    own_att = np.column_stack([_z(survey[a]) for a in ATTITUDES])
    con_att = np.column_stack([_z(Sattitude[a]) for a in ATTITUDES])
    demo = np.column_stack([_z(survey[c]) for c in DEMOGRAPHICS])
    deg = np.bincount(src, minlength=n).astype(float)
    logdeg = _z(np.log1p(deg))
    vill_att = np.column_stack([
        _z(pd.Series(survey[a].to_numpy(float)).groupby(village)
           .transform("mean").to_numpy())
        for a in ATTITUDES[:4]])

    # four-column blocks keep the estimator's encoder input width fixed
    W = {"shared": np.column_stack([demo[:, :3], logdeg]),
         "D": own_att[:, [0, 1, 2, 4]],
         "S": own_att[:, [0, 2, 3, 5]],
         "P": own_att[:, [0, 1, 3, 6]]}
    Z = {"shared": np.column_stack([vill_att[:, :3], demo[:, 3]]),
         "D": con_att[:, [0, 1, 2, 4]],
         "S": con_att[:, [0, 2, 3, 5]],
         "P": con_att[:, [0, 1, 3, 6]]}

    edge_index = np.vstack([src, dst])
    t = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32)
    data = NetworkCausalData(
        edge_index=torch.as_tensor(edge_index, dtype=torch.long),
        context=torch.stack([t(demo[:, 0]), t(demo[:, 1]), t(demo[:, 4]),
                             t(logdeg)], dim=1),
        W={k: t(v) for k, v in W.items()},
        Z={k: t(v) for k, v in Z.items()},
        lagged_behavior=t(np.nan_to_num(takeup) * first),
        treatment=t(intensive), S=t(S), P=t(P),
        outcome=t(np.nan_to_num(takeup)),
        eligible=torch.as_tensor(focal),
        community=torch.as_tensor(village, dtype=torch.long),
        latents={"U0": t(np.zeros((n, 2))), "UD": t(np.zeros((n, 2))),
                 "USbar": t(np.zeros(n)), "UPbar": t(np.zeros(n))},
        truth={"direct": float("nan"), "spillover": float("nan"),
               "peer": float("nan")},
        shift_info={}, graph_stats={
            "n": n, "m_directed": int(len(src)),
            "focal_second_round": int(focal.sum()),
            "villages": int(village.max()) + 1,
            "natural_villages": int(survey["address"].nunique()),
            "mean_out_degree": float(deg.mean()),
            "takeup_rate_focal": float(np.nanmean(takeup[focal])),
        },
    )
    frame = {"delay": delay, "intensive": intensive, "takeup": takeup,
             "default": default, "S": S, "P": P, "Zdefault": Zdefault,
             "info_none": survey["info_none"].to_numpy(float),
             "focal": focal, "village": village, "deg": deg,
             "n_first": n_first,
             "own_att": own_att, "demo": demo}
    return data, frame
