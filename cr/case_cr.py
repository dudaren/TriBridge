"""Insurance case study for the camera-ready (Cai, de Janvry, Sadoulet 2015).

The household survey of the archive was completed after the purchase decision,
so this version keeps only survey items whose content predates the sessions:
last season's disaster and yield loss, payouts received earlier from other
insurance, and the rice area. The attitude items used in the submission (risk
aversion, perceived disaster probability, trust in the government, predicted
share of buyers) were elicited after the decision and are not used.

Battery E: disaster_yes, disaster_loss (zero when no disaster was reported),
insurance_repay, log(1 + ricearea_2010).
W^0  own age, education, literacy, household size
Z^0  administrative-village means of E
W^k  own E, k in {D, S, P}
Z^k  mean of E over the first-round contacts, k in {D, S, P}
C    age, male, rice income share, log out-degree
"""
import pathlib
import numpy as np
import pandas as pd
import torch
from tribridge.casestudy import DATA, _z
from tribridge.dgp import NetworkCausalData


def load_case_pre():
    survey = pd.read_stata(DATA / "0422survey.dta", convert_categoricals=False)
    net = pd.read_stata(DATA / "0422allinforawnet.dta", convert_categoricals=False)
    survey = survey.dropna(subset=["id"]).copy()
    survey["id"] = survey["id"].astype("int64")
    survey = survey.drop_duplicates("id").reset_index(drop=True)
    idx = {v: i for i, v in enumerate(survey["id"].to_numpy())}
    n = len(survey)
    edges = net.dropna(subset=["id", "network_id"]).copy()
    edges = edges[edges["network_id"] != 99]
    src = edges["id"].astype("int64").map(idx); dst = edges["network_id"].astype("int64").map(idx)
    keep = src.notna() & dst.notna()
    pair = np.unique(np.stack([src[keep].to_numpy(int), dst[keep].to_numpy(int)]), axis=1)
    src, dst = pair[0], pair[1]
    ok = src != dst
    src, dst = src[ok], dst[ok]

    delay = survey["delay"].to_numpy(float); intensive = survey["intensive"].to_numpy(float)
    default = survey["default"].to_numpy(float); takeup = survey["takeup_survey"].to_numpy(float)
    village = pd.factorize(survey["village"].astype(str))[0]
    first = (delay == 0).astype(float)
    n_first = np.zeros(n); np.add.at(n_first, src, first[dst])

    def contact_mean(values):
        v = np.asarray(values, float)
        num = np.zeros(n); np.add.at(num, src, first[dst] * np.nan_to_num(v)[dst])
        out = np.zeros(n); nz = n_first > 0; out[nz] = num[nz] / n_first[nz]
        return out

    S = contact_mean(intensive); P = contact_mean(takeup); Zdefault = contact_mean(default)
    focal = (delay == 1) & (n_first > 0) & ~np.isnan(takeup)

    loss = survey["disaster_loss"].to_numpy(float)
    yes = survey["disaster_yes"].to_numpy(float)
    loss = np.where(np.isnan(loss) & (yes == 0), 0.0, loss)
    raw = {"disaster_yes": yes, "disaster_loss": loss,
           "insurance_repay": survey["insurance_repay"].to_numpy(float),
           "log_area": np.log1p(survey["ricearea_2010"].to_numpy(float))}
    fill = {k: np.where(np.isnan(v), np.nanmean(v), v) for k, v in raw.items()}
    own = np.column_stack([_z(fill[k]) for k in raw])
    con = np.column_stack([_z(contact_mean(fill[k])) for k in raw])
    vill = np.column_stack([_z(pd.Series(fill[k]).groupby(village).transform("mean").to_numpy()) for k in raw])
    demo = {c: _z(survey[c]) for c in ("age", "male", "educ", "agpop", "rice_inc", "literacy")}
    deg = np.bincount(src, minlength=n).astype(float); logdeg = _z(np.log1p(deg))

    W = {"shared": np.column_stack([demo["age"], demo["educ"], demo["literacy"], demo["agpop"]]),
         "D": own, "S": own, "P": own}
    Z = {"shared": vill, "D": con, "S": con, "P": con}
    t = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32)
    data = NetworkCausalData(
        # A row (src, dst) of the archive says that household src named contact dst,
        # so N_src contains dst. Messages run along the second index in the encoders,
        # hence contact -> household, and the buffer then removes every household
        # that named a held-out one.
        edge_index=torch.as_tensor(np.vstack([dst, src]), dtype=torch.long),
        context=torch.stack([t(demo["age"]), t(demo["male"]), t(demo["rice_inc"]), t(logdeg)], dim=1),
        W={k: t(v) for k, v in W.items()}, Z={k: t(v) for k, v in Z.items()},
        lagged_behavior=t(np.nan_to_num(takeup) * first), treatment=t(intensive), S=t(S), P=t(P),
        outcome=t(np.nan_to_num(takeup)), eligible=torch.as_tensor(focal),
        community=torch.as_tensor(village, dtype=torch.long),
        latents={"U0": t(np.zeros((n, 2))), "UD": t(np.zeros((n, 2))), "USbar": t(np.zeros(n)), "UPbar": t(np.zeros(n))},
        truth={"direct": float("nan"), "spillover": float("nan"), "peer": float("nan")}, shift_info={},
        graph_stats={"n": n, "m_directed": int(len(src)), "focal_second_round": int(focal.sum()),
                     "villages": int(village.max()) + 1, "natural_villages": int(survey["address"].nunique()),
                     "mean_out_degree": float(deg.mean()), "takeup_rate_focal": float(np.nanmean(takeup[focal]))})
    frame = {"delay": delay, "intensive": intensive, "takeup": takeup, "default": default, "S": S, "P": P,
             "Zdefault": Zdefault, "info_none": survey["info_none"].to_numpy(float), "focal": focal, "village": village,
             "natural": pd.factorize(survey["address"].astype(str))[0], "n_first": n_first,
             "demo": np.column_stack([demo[c] for c in ("age", "male", "educ", "agpop", "rice_inc", "literacy")])}
    return data, frame
